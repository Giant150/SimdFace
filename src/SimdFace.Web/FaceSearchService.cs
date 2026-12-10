using System.Collections.Concurrent;
using SimdFace;
using SimdFace.Imaging;

/// <summary>
/// 人脸搜索与注册
/// </summary>
public class FaceSearchService
{
    private readonly FaceDetector detector;
    private readonly FaceRecognizer recognizer;
    private readonly Func<(FaceDetector Detector, FaceRecognizer Recognizer)>? vulkanModels;

    /// <summary>
    /// 人脸管理
    /// </summary>
    private readonly ConcurrentDictionary<string, float[]> faceManage = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>使用已加载的人脸检测和识别模型创建搜索服务。</summary>
    /// <param name="detector">CPU YuNet 检测器。</param>
    /// <param name="recognizer">CPU SFace 特征提取器。</param>
    /// <param name="vulkanModels">按需取得 Vulkan 检测器和特征提取器的工厂。</param>
    public FaceSearchService(FaceDetector detector, FaceRecognizer recognizer,
        Func<(FaceDetector Detector, FaceRecognizer Recognizer)>? vulkanModels = null)
    {
        ArgumentNullException.ThrowIfNull(detector);
        ArgumentNullException.ThrowIfNull(recognizer);
        this.detector = detector;
        this.recognizer = recognizer;
        this.vulkanModels = vulkanModels;
    }

    /// <summary>使用指定推理后端注册人脸。</summary>
    /// <param name="name">用于搜索结果的唯一名称（忽略大小写）。</param>
    /// <param name="file">编码后且恰好包含一张人脸的图像。</param>
    /// <param name="backend">请求的推理后端：<c>cpu</c> 或 <c>vulkan</c>。</param>
    /// <param name="cancellationToken">取消注册操作的令牌。</param>
    /// <returns>成功新增名称时为 <see langword="true"/>；名称已注册时为 <see langword="false"/>。</returns>
    public Task<bool> RegistAsync(FaceRegisterModel model)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model.Name);
        ValidateBackend(model.Backend);
        model.CancellationToken.ThrowIfCancellationRequested();
        var image = CopyAndValidate(model.File.Span);
        return Task.Run(() =>
        {
            model.CancellationToken.ThrowIfCancellationRequested();
            if (faceManage.ContainsKey(model.Name))
                return false;
            var models = GetModels(model.Backend);
            float[] embedding = ExtractEmbedding(image, model.Name, model.ScoreThreshold, models.Detector, models.Recognizer, model.CancellationToken);
            model.CancellationToken.ThrowIfCancellationRequested();
            if (faceManage.ContainsKey(model.Name))
            {
                faceManage[model.Name] = embedding;
                return true;
            }
            return faceManage.TryAdd(model.Name, embedding);
        }, model.CancellationToken);
    }

    /// <summary>
    /// 人脸批量初始化
    /// </summary>
    /// <param name="model"></param>
    /// <returns></returns>
    public Task BatchInitAsync(FaceBatchInitModel model)
    {
        var files = Directory.GetFiles(model.Path, "*.*", SearchOption.TopDirectoryOnly)
            .Where(f => f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".png", StringComparison.OrdinalIgnoreCase))
            .ToList();
        ValidateBackend(model.Backend);
        return Task.Run(() =>
        {
            var models = GetModels(model.Backend);
            foreach (var file in files)
            {
                var name = Path.GetFileNameWithoutExtension(file);
                if (faceManage.ContainsKey(name)) continue;
                model.CancellationToken.ThrowIfCancellationRequested();
                var image = CopyAndValidate(File.ReadAllBytes(file));
                float[] embedding = ExtractEmbedding(image, name, model.ScoreThreshold, models.Detector, models.Recognizer, model.CancellationToken);
                faceManage.TryAdd(name, embedding);
            }
        }, model.CancellationToken);
    }

    /// <summary>使用指定推理后端搜索已注册的人脸。</summary>
    /// <param name="file">编码后且恰好包含一张人脸的图像。</param>
    /// <param name="backend">请求的推理后端：<c>cpu</c> 或 <c>vulkan</c>。</param>
    /// <param name="cancellationToken">取消搜索操作的令牌。</param>
    /// <returns>最高相似度达到核验阈值的名称；没有匹配项时为空字符串。</returns>
    public Task<string> SearchAsync(FaceSearchModel model)
    {
        ValidateBackend(model.Backend);
        model.CancellationToken.ThrowIfCancellationRequested();
        var image = CopyAndValidate(model.File.Span);
        return Task.Run(() =>
        {
            model.CancellationToken.ThrowIfCancellationRequested();
            var models = GetModels(model.Backend);
            float[] embedding = ExtractEmbedding(image, "搜索照片", model.ScoreThreshold, models.Detector, models.Recognizer, model.CancellationToken);
            string bestName = string.Empty;
            float bestSimilarity = model.MatchThreshold;
            foreach (var face in faceManage)
            {
                model.CancellationToken.ThrowIfCancellationRequested();
                float similarity = FaceRecognizer.CosineSimilarity(embedding, face.Value);
                if (similarity > bestSimilarity)
                {
                    bestSimilarity = similarity;
                    bestName = face.Key;
                }
            }
            return bestName;
        }, model.CancellationToken);
    }

    private static byte[] CopyAndValidate(ReadOnlySpan<byte> file)
    {
        if (file.IsEmpty || file.Length > ImageDecoder.MaxFileBytes)
            throw new InvalidDataException($"Image file must contain between 1 and {ImageDecoder.MaxFileBytes / (1024 * 1024)} MiB.");
        return file.ToArray();
    }

    private void ValidateBackend(string backend)
    {
        if (backend is not ("cpu" or "vulkan"))
            throw new ArgumentException("推理后端必须是 cpu 或 vulkan。", nameof(backend));
        if (backend == "vulkan" && vulkanModels is null)
            throw new NotSupportedException("未配置 Vulkan 检测器和特征提取器。");
    }

    private (FaceDetector Detector, FaceRecognizer Recognizer) GetModels(string backend) =>
        backend == "cpu" ? (detector, recognizer) : vulkanModels!();

    private static float[] ExtractEmbedding(byte[] file, string label, float scoreThreshold, FaceDetector detector,
        FaceRecognizer recognizer, CancellationToken cancellationToken)
    {
        var image = ImageDecoder.Decode(file, label, cancellationToken: cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        var faces = detector.Detect(image.Rgb, image.Width, image.Height, scoreThreshold);
        cancellationToken.ThrowIfCancellationRequested();
        if (faces.Count != 1)
            throw new InvalidDataException($"Expected exactly one face in {label}, but detected {faces.Count}.");
        return recognizer.EmbedForVerification(image.Rgb, image.Width, image.Height, faces[0].Landmarks, cancellationToken);
    }
}

/// <summary>
/// 人脸注册
/// </summary>
/// <param name="Name">名称</param>
/// <param name="File">文件</param>
/// <param name="Backend">cpu 或 vulkan</param>
/// <param name="ScoreThreshold">检测置信度的下限，取值范围为 (0, 1]。</param>
/// <param name="CancellationToken">取消令牌</param>
public sealed record FaceRegisterModel(
    string Name,
    ReadOnlyMemory<byte> File,
    string Backend,
    float ScoreThreshold = FaceDetector.DefaultScoreThreshold,
    CancellationToken CancellationToken = default);

/// <summary>
/// 人脸批量注册
/// </summary>
/// <param name="Path">文件路径</param>
/// <param name="Backend">cpu 或 vulkan</param>
/// <param name="ScoreThreshold">检测置信度的下限，取值范围为 (0, 1]。</param>
/// <param name="CancellationToken">取消令牌</param>
public sealed record FaceBatchInitModel(
    string Path,
    string Backend,
    float ScoreThreshold = FaceDetector.DefaultScoreThreshold,
    CancellationToken CancellationToken = default);

/// <summary>
/// 人脸搜索
/// </summary>
/// <param name="Name">名称</param>
/// <param name="File">文件</param>
/// <param name="Backend">cpu 或 vulkan</param>
/// <param name="ScoreThreshold">检测置信度的下限，取值范围为 (0, 1]。</param>
/// <param name="MatchThreshold">匹配阈值，取值范围为 (0, 1]。</param>
/// <param name="CancellationToken">取消令牌</param>
public sealed record FaceSearchModel(
    ReadOnlyMemory<byte> File,
    string Backend,
    float ScoreThreshold = FaceDetector.DefaultScoreThreshold,
    float MatchThreshold = FaceVerificationSession.MatchThreshold,
    CancellationToken CancellationToken = default);
