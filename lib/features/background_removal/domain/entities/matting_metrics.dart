/// Detailed timing, resolution, and hardware metrics for a matting run.
class MattingMetrics {
  const MattingMetrics({
    required this.originalWidth,
    required this.originalHeight,
    required this.inferenceWidth,
    required this.inferenceHeight,
    required this.refinementWidth,
    required this.refinementHeight,
    required this.decodeMs,
    required this.inferenceMs,
    required this.refinementMs,
    required this.compositingAndEncodeMs,
    required this.totalMs,
    required this.executionProvider,
    required this.outputPngBytesLength,
    required this.exifOrientationApplied,
    required this.iccProfilePreserved,
  });

  final int originalWidth;
  final int originalHeight;
  final int inferenceWidth;
  final int inferenceHeight;
  final int refinementWidth;
  final int refinementHeight;
  final int decodeMs;
  final int inferenceMs;
  final int refinementMs;
  final int compositingAndEncodeMs;
  final int totalMs;
  final String executionProvider;
  final int outputPngBytesLength;
  final int exifOrientationApplied;
  final bool iccProfilePreserved;

  double get megapixels => (originalWidth * originalHeight) / 1000000.0;

  double get outputSizeMb => outputPngBytesLength / (1024 * 1024);

  String get resolutionLabel => '$originalWidth × $originalHeight';
}
