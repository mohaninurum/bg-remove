/// Verified specification for `u2netp.onnx` (4.36 MB lightweight U2-Net).
///
/// Used as the semantic foreground gate in the Dual-AI "Deep Remove" pipeline
/// so cluttered outdoor backgrounds, trees, furniture, and screenshot UI frames
/// are cleanly rejected while MODNet extracts fine hair strands inside the gate.
///
/// Verified against `u2netp.onnx`:
/// - Input tensor name: `input.1`, shape `[1, 3, 320, 320]` (`tensor(float)`)
/// - Output tensor name: `1959`, shape `[1, 1, 320, 320]` (`tensor(float)`)
/// - Normalization: ImageNet `(pixel / 255.0 - mean) / std`
class U2NetPModelSpec {
  const U2NetPModelSpec._();

  static const String assetPath = 'assets/models/u2netp.onnx';
  static const String localFileName = 'u2netp_v1.onnx';

  static const String inputName = 'input.1';
  static const String outputName = '1959';

  static const int inputSize = 320;

  static const List<double> imageMean = [0.485, 0.456, 0.406];
  static const List<double> imageStd = [0.229, 0.224, 0.225];
}
