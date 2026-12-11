using SimdFace;
using SimdFace.Imaging;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Reflection.Emit;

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
    public Task<FaceRegisterResult> RegistAsync(FaceRegisterModel model)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model.Name);
        ValidateBackend(model.Backend);
        model.CancellationToken.ThrowIfCancellationRequested();
        var file = CopyAndValidate(model.File.Span);
        return Task.Run(() =>
        {
            var timer = new Stopwatch();
            timer.Start();
            model.CancellationToken.ThrowIfCancellationRequested();
            var models = GetModels(model.Backend);

            var image = ImageDecoder.Decode(file, model.Name, cancellationToken: model.CancellationToken);
            model.CancellationToken.ThrowIfCancellationRequested();
            var faces = models.Detector.Detect(image.Rgb, image.Width, image.Height, model.ScoreThreshold);
            model.CancellationToken.ThrowIfCancellationRequested();
            if (faces.Count != 1)
            {
                timer.Stop();
                return new FaceRegisterResult(false, faceManage.Count, timer.ElapsedMilliseconds, 0, $"{model.Name} 图像中只应包含1个人脸，但检测到 {faces.Count} 个.");
            }
            var face = faces[0];
            var embedding = models.Recognizer.EmbedForVerification(image.Rgb, image.Width, image.Height, face.Landmarks, model.CancellationToken);
            if (faceManage.ContainsKey(model.Name))
            {
                faceManage[model.Name] = embedding;
                timer.Stop();
                return new FaceRegisterResult(true, faceManage.Count, timer.ElapsedMilliseconds, face.Score, $"{model.Name} 已注册，更新完成");
            }
            else
            {
                faceManage.TryAdd(model.Name, embedding);
                timer.Stop();
                return new FaceRegisterResult(true, faceManage.Count, timer.ElapsedMilliseconds, face.Score, $"{model.Name} 注册成功。");
            }
        }, model.CancellationToken);
    }

    /// <summary>
    /// 人脸批量初始化
    /// </summary>
    /// <param name="model"></param>
    /// <returns></returns>
    public Task BatchInitAsync(FaceBatchInitModel model)
    {
        var extension = new List<string>() { ".jpg", ".png", ".jpeg" };
        var files = Directory.GetFiles(model.Path, "*.*", SearchOption.TopDirectoryOnly)
            .Where(f => extension.Contains(Path.GetExtension(f).ToLowerInvariant()))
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
                var imgByte = CopyAndValidate(File.ReadAllBytes(file));
                var image = ImageDecoder.Decode(imgByte, name, cancellationToken: model.CancellationToken);
                model.CancellationToken.ThrowIfCancellationRequested();
                var faces = models.Detector.Detect(image.Rgb, image.Width, image.Height, model.ScoreThreshold);
                model.CancellationToken.ThrowIfCancellationRequested();
                if (faces.Count != 1) continue;
                var face = faces[0];
                var embedding = models.Recognizer.EmbedForVerification(image.Rgb, image.Width, image.Height, face.Landmarks, model.CancellationToken);
                //float[] embedding = ExtractEmbedding(image, name, model.ScoreThreshold, models.Detector, models.Recognizer, model.CancellationToken);
                faceManage.TryAdd(name, embedding);
            }
        }, model.CancellationToken);
    }

    /// <summary>使用指定推理后端搜索已注册的人脸。</summary>
    /// <param name="file">编码后且恰好包含一张人脸的图像。</param>
    /// <param name="backend">请求的推理后端：<c>cpu</c> 或 <c>vulkan</c>。</param>
    /// <param name="cancellationToken">取消搜索操作的令牌。</param>
    /// <returns>最高相似度达到核验阈值的名称；没有匹配项时为空字符串。</returns>
    public Task<FaceSearchResult> SearchAsync(FaceSearchModel model)
    {
        ValidateBackend(model.Backend);
        model.CancellationToken.ThrowIfCancellationRequested();
        var file = CopyAndValidate(model.File.Span);
        return Task.Run(() =>
        {
            var timer = new Stopwatch();
            timer.Start();
            model.CancellationToken.ThrowIfCancellationRequested();
            var models = GetModels(model.Backend);
            //float[] embedding = ExtractEmbedding(image, "搜索照片", model.ScoreThreshold, models.Detector, models.Recognizer, model.CancellationToken);

            var image = ImageDecoder.Decode(file, "搜索照片", cancellationToken: model.CancellationToken);
            model.CancellationToken.ThrowIfCancellationRequested();
            var faces = models.Detector.Detect(image.Rgb, image.Width, image.Height, model.ScoreThreshold);
            model.CancellationToken.ThrowIfCancellationRequested();
            if (faces.Count != 1)
            {
                timer.Stop();
                return new FaceSearchResult(false, string.Empty, faceManage.Count, timer.ElapsedMilliseconds, 0, $"搜索照片图像中只应包含1个人脸，但检测到 {faces.Count} 个.");
                //throw new InvalidDataException($"图像中只应包含1个人脸，但检测到 {faces.Count} 个.");
            }
            var embedding = models.Recognizer.EmbedForVerification(image.Rgb, image.Width, image.Height, faces[0].Landmarks, model.CancellationToken);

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
            timer.Stop();
            return new FaceSearchResult(true, bestName, faceManage.Count, timer.ElapsedMilliseconds, bestSimilarity, $"识别为：{bestName}");
        }, model.CancellationToken);
    }

    private static byte[] CopyAndValidate(ReadOnlySpan<byte> file)
    {
        if (file.IsEmpty || file.Length > ImageDecoder.MaxFileBytes)
            throw new InvalidDataException($"图片大小只能在 1 ~ {ImageDecoder.MaxFileBytes / (1024 * 1024)} MiB.");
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
            throw new InvalidDataException($"{label} 图像中只应包含1个人脸，但检测到 {faces.Count} 个.");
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
/// 人脸注册返回数据
/// </summary>
/// <param name="Success">是否成功</param>
/// <param name="FaceCount">注册人脸数量</param>
/// <param name="Elapsed">本次用时(毫秒)</param>
/// <param name="Score">检测置信度</param>
/// <param name="Message">消息</param>
public sealed record FaceRegisterResult(
    bool Success,
    int FaceCount,
    long Elapsed,
    float Score,
    string Message);

/// <summary>
/// 人脸搜索
/// </summary>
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

/// <summary>
/// 人脸搜索返回数据
/// </summary>
/// <param name="Success">是否成功</param>
/// <param name="Name">识别名称</param>
/// <param name="FaceCount">注册人脸数量</param>
/// <param name="Elapsed">本次用时(毫秒)</param>
/// <param name="Threshold">匹配值</param>
/// <param name="Message">消息</param>
public sealed record FaceSearchResult(
    bool Success,
    string Name,
    int FaceCount,
    long Elapsed,
    float Threshold,
    string Message);
