import 'dart:math' as math;

/// Verified specification for Xenova/modnet (ONNX export of ZHKKKe/MODNet).
///
/// Verified against `onnx/model.onnx` and `preprocessor_config.json`:
/// - Input tensor name: `input`
/// - Input shape: `[batch_size, 3, height, width]` (`tensor(float)`, NCHW RGB)
/// - Output tensor name: `output`
/// - Output shape: `[batch_size, 1, height, width]` (`tensor(float)` in `[0.0, 1.0]`)
/// - Resize rule: shortest edge = 512, divisible by 32
/// - Normalization: `(pixel / 255.0 - 0.5) / 0.5` == `(pixel / 127.5) - 1.0`
class ModnetModelSpec {
  const ModnetModelSpec._();

  static const String assetPath = 'assets/models/modnet.onnx';
  static const String localFileName = 'modnet_fp32_v1.onnx';

  static const String inputName = 'input';
  static const String outputName = 'output';

  static const int shortestEdge = 512;
  static const int sizeDivisibility = 32;

  /// Caps the longest inference dimension for extreme panoramic aspect ratios
  /// to protect 4GB RAM mobile devices from oversized intermediate tensors.
  static const int maxInferenceLongEdge = 1024;

  static const List<double> imageMean = [0.5, 0.5, 0.5];
  static const List<double> imageStd = [0.5, 0.5, 0.5];

  /// Computes `(width, height)` for MODNet inference preserving aspect ratio
  /// with shortest edge = 512 and both dimensions divisible by 32.
  static ({int width, int height}) computeInferenceSize(
    int origWidth,
    int origHeight,
  ) {
    if (origWidth <= 0 || origHeight <= 0) {
      return (width: shortestEdge, height: shortestEdge);
    }

    double rw;
    double rh;
    if (origWidth >= origHeight) {
      rh = shortestEdge.toDouble();
      rw = (origWidth / origHeight) * shortestEdge;
    } else {
      rw = shortestEdge.toDouble();
      rh = (origHeight / origWidth) * shortestEdge;
    }

    // Clamp extreme panoramas so inference tensor stays bounded on 4GB devices.
    final longSide = math.max(rw, rh);
    if (longSide > maxInferenceLongEdge) {
      final scale = maxInferenceLongEdge / longSide;
      rw *= scale;
      rh *= scale;
    }

    final width = _roundToDivisible(rw, sizeDivisibility);
    final height = _roundToDivisible(rh, sizeDivisibility);
    return (width: width, height: height);
  }

  static int _roundToDivisible(double value, int divisor) {
    final rounded = (value / divisor).round() * divisor;
    return math.max(divisor, rounded);
  }
}
