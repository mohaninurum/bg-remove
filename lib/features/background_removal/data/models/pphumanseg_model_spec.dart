/// Verified specification for `pphumanseg.onnx` (5.88 MB PP-HumanSeg 2023mar).
///
/// Used as the ultra-fast (~7ms CPU) human silhouette gate & interior body
/// rescue model in the Triple-AI "Deep Remove" pipeline so outdoor trees, towers,
/// benches, sky, and ground are rejected while bodies/limbs remain 100% solid.
///
/// Verified against `human_segmentation_pphumanseg_2023mar.onnx`:
/// - Input tensor name: `x`, shape `[1, 3, 192, 192]` (`tensor(float)`)
/// - Normalization: `(pixel / 127.5) - 1.0` (`[-1.0, 1.0]`, matching MODNet)
/// - Output tensor name: `save_infer_model/scale_0.tmp_1`, shape `[1, 2, 192, 192]`
/// - Output values are already softmaxed (`ch0 + ch1 == 1.0`); channel `1` is human probability.
class PPHumanSegModelSpec {
  const PPHumanSegModelSpec._();

  static const String assetPath = 'assets/models/pphumanseg.onnx';
  static const String localFileName = 'pphumanseg_2023mar_v1.onnx';

  static const String inputName = 'x';
  static const String outputName = 'save_infer_model/scale_0.tmp_1';

  static const int inputSize = 192;
  static const int humanClassIndex = 1;
}
