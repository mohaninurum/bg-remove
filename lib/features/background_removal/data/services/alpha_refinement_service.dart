import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

import '../models/alpha_refinement_config.dart';

/// Working-resolution maps produced by multi-radius F/B sampling, color-line
/// hair separation, and exact 3-channel RGB Guided Filtering.
class AlphaRefinementMaps {
  const AlphaRefinementMaps({
    required this.width,
    required this.height,
    required this.refinedAlpha,
    required this.meanAr,
    required this.meanAg,
    required this.meanAb,
    required this.meanB,
    required this.fgR,
    required this.fgG,
    required this.fgB,
    required this.bgR,
    required this.bgG,
    required this.bgB,
    required this.fbAvailability,
    required this.config,
  });

  final int width;
  final int height;
  final Float32List refinedAlpha;
  final Float32List meanAr;
  final Float32List meanAg;
  final Float32List meanAb;
  final Float32List meanB;
  final Float32List fgR;
  final Float32List fgG;
  final Float32List fgB;
  final Float32List bgR;
  final Float32List bgG;
  final Float32List bgB;
  final Float32List fbAvailability;
  final AlphaRefinementConfig config;
}

/// Edge-aware portrait hair refinement combining:
/// 1. Catmull-Rom bicubic upsampling of the MODNet matte
/// 2. Multi-radius (r=5 & r=15) local Foreground & Background estimation
/// 3. Color-line alpha separation in wispy hair & translucent pockets
/// 4. Exact 3-channel RGB Guided Filter (`a_R*R + a_G*G + a_B*B + b`)
class AlphaRefinementService {
  const AlphaRefinementService();

  /// Removes small disconnected foreground islands (e.g., screenshot UI badges,
  /// corner clutter, caption text blobs) while preserving multi-person subjects.
  static void removeDisconnectedIslands(
    Float32List alpha,
    int width,
    int height, {
    double threshold = 0.28,
    double minRelativeArea = 0.10,
  }) {
    final total = width * height;
    if (total == 0) return;

    final labels = Int32List(total);
    final queue = Int32List(total);
    final areas = <int>[0];
    var currentLabel = 0;

    for (var start = 0; start < total; start++) {
      if (alpha[start] < threshold || labels[start] != 0) continue;
      currentLabel++;
      var head = 0;
      var tail = 0;
      queue[tail++] = start;
      labels[start] = currentLabel;

      while (head < tail) {
        final idx = queue[head++];
        final x = idx % width;
        final y = idx ~/ width;

        if (x > 0) {
          final n = idx - 1;
          if (labels[n] == 0 && alpha[n] >= threshold) {
            labels[n] = currentLabel;
            queue[tail++] = n;
          }
        }
        if (x + 1 < width) {
          final n = idx + 1;
          if (labels[n] == 0 && alpha[n] >= threshold) {
            labels[n] = currentLabel;
            queue[tail++] = n;
          }
        }
        if (y > 0) {
          final n = idx - width;
          if (labels[n] == 0 && alpha[n] >= threshold) {
            labels[n] = currentLabel;
            queue[tail++] = n;
          }
        }
        if (y + 1 < height) {
          final n = idx + width;
          if (labels[n] == 0 && alpha[n] >= threshold) {
            labels[n] = currentLabel;
            queue[tail++] = n;
          }
        }
      }
      areas.add(tail);
    }

    if (currentLabel <= 1) return;

    var maxArea = 0;
    for (var i = 1; i <= currentLabel; i++) {
      if (areas[i] > maxArea) maxArea = areas[i];
    }
    final minKeep = (maxArea * minRelativeArea).round();
    final keep = List<bool>.generate(
      currentLabel + 1,
      (i) => i > 0 && areas[i] >= minKeep,
    );

    // Suppress discarded islands and their immediate 2px soft halo fringe.
    final discardMask = Uint8List(total);
    for (var i = 0; i < total; i++) {
      final lbl = labels[i];
      if (lbl > 0 && !keep[lbl]) {
        discardMask[i] = 1;
      }
    }

    for (var y = 0; y < height; y++) {
      final row = y * width;
      for (var x = 0; x < width; x++) {
        final idx = row + x;
        if (discardMask[idx] == 1) {
          alpha[idx] = 0.0;
          continue;
        }
        if (alpha[idx] > 0.0 && alpha[idx] < threshold) {
          var nearDiscard = false;
          final y0 = math.max(0, y - 2);
          final y1 = math.min(height - 1, y + 2);
          final x0 = math.max(0, x - 2);
          final x1 = math.min(width - 1, x + 2);
          for (var ny = y0; ny <= y1 && !nearDiscard; ny++) {
            final nRow = ny * width;
            for (var nx = x0; nx <= x1; nx++) {
              if (discardMask[nRow + nx] == 1) {
                nearDiscard = true;
                break;
              }
            }
          }
          if (nearDiscard) {
            alpha[idx] = 0.0;
          }
        }
      }
    }
  }

  /// Copies inner border rows/columns outward into the outer [borderPx] pixels
  /// using `max` continuity so subjects touching frame edges never suffer
  /// segmentation boundary padding dips.
  static void clampMaskBorder(
    Float32List mask,
    int width,
    int height, {
    int borderPx = 2,
  }) {
    if (width <= borderPx * 2 || height <= borderPx * 2) return;
    final topRef = borderPx;
    final bottomRef = height - 1 - borderPx;
    for (var y = 0; y < borderPx; y++) {
      final topRow = y * width;
      final topRefRow = topRef * width;
      final botRow = (height - 1 - y) * width;
      final botRefRow = bottomRef * width;
      for (var x = 0; x < width; x++) {
        if (mask[topRefRow + x] > mask[topRow + x]) {
          mask[topRow + x] = mask[topRefRow + x];
        }
        if (mask[botRefRow + x] > mask[botRow + x]) {
          mask[botRow + x] = mask[botRefRow + x];
        }
      }
    }

    final leftRef = borderPx;
    final rightRef = width - 1 - borderPx;
    for (var y = 0; y < height; y++) {
      final row = y * width;
      final lVal = mask[row + leftRef];
      final rVal = mask[row + rightRef];
      for (var x = 0; x < borderPx; x++) {
        if (lVal > mask[row + x]) mask[row + x] = lVal;
        if (rVal > mask[row + width - 1 - x]) mask[row + width - 1 - x] = rVal;
      }
    }
  }

  /// Protects solid interior human body/clothing pixels using an eroded core of
  /// `PP-HumanSeg`, then applies a Dual-Zone Human Gate:
  /// - Tight core zone (`~4px` @ 1024px) keeps bodies, clothes, and hair roots 100%.
  /// - Outer hair halo zone (`~20px` @ 1024px) preserves fine high-confidence hair
  ///   strands while suppressing diffuse outdoor trees, towers, sky, and benches.
  static void applyHumanBodyRescueAndDualZoneGate({
    required Float32List modnetAlpha,
    required Float32List humanSegWorking,
    required int width,
    required int height,
  }) {
    final count = width * height;
    if (count == 0) return;

    final sat = Float64List((width + 1) * (height + 1));

    // Step 1: Interior human core rescue so dark pants, shirts, and limbs are
    // never cut off or thinned even where MODNet dips inside textured fabrics.
    final highBody = Float32List(count);
    for (var i = 0; i < count; i++) {
      highBody[i] = humanSegWorking[i] > 0.68 ? 1.0 : 0.0;
    }
    final erodedCore = _boxFilterStatic(highBody, width, height, 4, sat);

    for (var i = 0; i < count; i++) {
      final coreStrength = ((erodedCore[i] - 0.84) / 0.16).clamp(0.0, 1.0);
      final ppWeight = ((humanSegWorking[i] - 0.30) / 0.45).clamp(0.0, 1.0);
      final rescue = coreStrength * ppWeight;
      if (rescue > modnetAlpha[i]) {
        modnetAlpha[i] = rescue;
      }
    }

    // Step 2: Dual-Zone Human Gate.
    final maxDim = width > height ? width : height;
    final rTight = ((4 * maxDim) / 1024.0).round().clamp(3, 8);
    final rHalo = ((20 * maxDim) / 1024.0).round().clamp(8, 28);

    final binTight = Float32List(count);
    final binHalo = Float32List(count);
    for (var i = 0; i < count; i++) {
      final h = humanSegWorking[i];
      binTight[i] = h > 0.24 ? 1.0 : 0.0;
      binHalo[i] = h > 0.14 ? 1.0 : 0.0;
    }

    final tightBox = _boxFilterStatic(binTight, width, height, rTight, sat);
    final haloBox = _boxFilterStatic(binHalo, width, height, rHalo, sat);

    for (var i = 0; i < count; i++) {
      final tightGate = (tightBox[i] * 8.0).clamp(0.0, 1.0);
      final haloGate = (haloBox[i] * 7.0).clamp(0.0, 1.0);
      final haloOnly = haloGate > tightGate ? (haloGate - tightGate) : 0.0;

      final m = modnetAlpha[i];
      final strandKeep = ((m - 0.38) / 0.38).clamp(0.0, 1.0);
      final gate = (tightGate + haloOnly * strandKeep).clamp(0.0, 1.0);
      modnetAlpha[i] = m * gate;
    }
  }

  /// Applies a dilated semantic gate from U2NetP (`u2pAlpha` upsampled to
  /// `w x h`) as non-human object fallback while keeping MODNet's crisp detail.
  static void applySemanticSpatialGate({
    required Float32List modnetAlpha,
    required Float32List u2pAlphaWorking,
    required int width,
    required int height,
    int dilationRadius = 26,
  }) {
    final count = width * height;
    if (count == 0) return;

    final uBinary = Float32List(count);
    for (var i = 0; i < count; i++) {
      uBinary[i] = u2pAlphaWorking[i] > 0.12 ? 1.0 : 0.0;
    }

    final sat = Float64List((width + 1) * (height + 1));
    final uDilated = _boxFilterStatic(uBinary, width, height, dilationRadius, sat);

    for (var i = 0; i < count; i++) {
      final gate = (uDilated[i] * 8.0).clamp(0.0, 1.0);
      final m = modnetAlpha[i];
      final softFloor = m > 0.97 ? 0.90 : 0.0;
      final weight = gate > softFloor ? gate : softFloor;
      modnetAlpha[i] = m * weight;
    }
  }

  /// Computes working-resolution refinement maps.
  /// If [preUpsampledAlpha] is provided (e.g. from a 2-pass subject crop), it
  /// must have size `guideImage.width * guideImage.height` and is used directly.
  AlphaRefinementMaps computeRefinementMaps({
    required Float32List rawAlpha,
    required int infWidth,
    required int infHeight,
    required img.Image guideImage,
    required AlphaRefinementConfig config,
    Float32List? preUpsampledAlpha,
  }) {
    final w = guideImage.width;
    final h = guideImage.height;
    final count = w * h;

    // 1. Catmull-Rom bicubic upsampling of MODNet alpha matte (unless pre-fused).
    final p = preUpsampledAlpha ??
        _upsampleBicubic(rawAlpha, infWidth, infHeight, w, h);

    // 2. Extract normalized RGB floats from working guide image.
    final guideR = Float32List(count);
    final guideG = Float32List(count);
    final guideB = Float32List(count);

    final rawData = guideImage.data;
    if (rawData is img.ImageDataUint8 &&
        (guideImage.numChannels == 3 || guideImage.numChannels == 4)) {
      final bytes = rawData.data;
      final ch = guideImage.numChannels;
      const inv255 = 1.0 / 255.0;
      var sIdx = 0;
      for (var i = 0; i < count; i++) {
        guideR[i] = bytes[sIdx] * inv255;
        guideG[i] = bytes[sIdx + 1] * inv255;
        guideB[i] = bytes[sIdx + 2] * inv255;
        sIdx += ch;
      }
    } else {
      var idx = 0;
      for (var y = 0; y < h; y++) {
        for (var x = 0; x < w; x++) {
          final px = guideImage.getPixel(x, y);
          guideR[idx] = px.rNormalized.toDouble();
          guideG[idx] = px.gNormalized.toDouble();
          guideB[idx] = px.bNormalized.toDouble();
          idx++;
        }
      }
    }

    final sat = Float64List((w + 1) * (h + 1));

    // 3. Multi-radius local pure Foreground F and Background B estimation.
    //    Tight radius prevents sky/hill mixing near horizon boundaries; larger
    //    radius smoothly fills deeper hair pockets.
    final wf = Float32List(count);
    final wb = Float32List(count);
    final wfR = Float32List(count);
    final wfG = Float32List(count);
    final wfB = Float32List(count);
    final wbR = Float32List(count);
    final wbG = Float32List(count);
    final wbB = Float32List(count);

    final fgThresh = config.foregroundWeightThreshold;
    final fgSpan = 1.0 / math.max(0.01, 1.0 - fgThresh);
    final bgThresh = config.backgroundWeightThreshold;
    final bgSpan = 1.0 / math.max(0.01, bgThresh);

    for (var i = 0; i < count; i++) {
      final a = p[i];
      if (a > fgThresh) {
        final wt = (a - fgThresh) * fgSpan;
        final wt2 = wt * wt;
        wf[i] = wt2;
        wfR[i] = guideR[i] * wt2;
        wfG[i] = guideG[i] * wt2;
        wfB[i] = guideB[i] * wt2;
      } else if (a < bgThresh) {
        final wt = (bgThresh - a) * bgSpan;
        final wt2 = wt * wt;
        wb[i] = wt2;
        wbR[i] = guideR[i] * wt2;
        wbG[i] = guideG[i] * wt2;
        wbB[i] = guideB[i] * wt2;
      }
    }

    final rSmall = config.colorLineSmallRadius;
    final rLarge = config.colorLineLargeRadius;

    final boxWfS = _boxFilter(wf, w, h, rSmall, sat);
    final boxWbS = _boxFilter(wb, w, h, rSmall, sat);
    final boxWfRS = _boxFilter(wfR, w, h, rSmall, sat);
    final boxWfGS = _boxFilter(wfG, w, h, rSmall, sat);
    final boxWfBS = _boxFilter(wfB, w, h, rSmall, sat);
    final boxWbRS = _boxFilter(wbR, w, h, rSmall, sat);
    final boxWbGS = _boxFilter(wbG, w, h, rSmall, sat);
    final boxWbBS = _boxFilter(wbB, w, h, rSmall, sat);

    final boxWfL = _boxFilter(wf, w, h, rLarge, sat);
    final boxWbL = _boxFilter(wb, w, h, rLarge, sat);
    final boxWfRL = _boxFilter(wfR, w, h, rLarge, sat);
    final boxWfGL = _boxFilter(wfG, w, h, rLarge, sat);
    final boxWfBL = _boxFilter(wfB, w, h, rLarge, sat);
    final boxWbRL = _boxFilter(wbR, w, h, rLarge, sat);
    final boxWbGL = _boxFilter(wbG, w, h, rLarge, sat);
    final boxWbBL = _boxFilter(wbB, w, h, rLarge, sat);

    final fgR = Float32List(count);
    final fgG = Float32List(count);
    final fgB = Float32List(count);
    final bgR = Float32List(count);
    final bgG = Float32List(count);
    final bgB = Float32List(count);
    final fbAvailability = Float32List(count);
    final alphaCl = Float32List(count);
    final edgeWeightBuf = Float32List(count);

    for (var i = 0; i < count; i++) {
      final bwfS = boxWfS[i];
      final bwbS = boxWbS[i];
      final bwfL = boxWfL[i];
      final bwbL = boxWbL[i];

      final invFS = 1.0 / (bwfS + 1e-6);
      final invBS = 1.0 / (bwbS + 1e-6);
      final invFL = 1.0 / (bwfL + 1e-6);
      final invBL = 1.0 / (bwbL + 1e-6);

      final wSF = (bwfS * 60.0).clamp(0.0, 1.0);
      final wSB = (bwbS * 60.0).clamp(0.0, 1.0);

      final fRS = bwfS > 1e-5 ? (boxWfRS[i] * invFS).clamp(0.0, 1.0) : guideR[i];
      final fGS = bwfS > 1e-5 ? (boxWfGS[i] * invFS).clamp(0.0, 1.0) : guideG[i];
      final fBS = bwfS > 1e-5 ? (boxWfBS[i] * invFS).clamp(0.0, 1.0) : guideB[i];
      final fRL = bwfL > 1e-5 ? (boxWfRL[i] * invFL).clamp(0.0, 1.0) : guideR[i];
      final fGL = bwfL > 1e-5 ? (boxWfGL[i] * invFL).clamp(0.0, 1.0) : guideG[i];
      final fBL = bwfL > 1e-5 ? (boxWfBL[i] * invFL).clamp(0.0, 1.0) : guideB[i];

      final bRS = bwbS > 1e-5 ? (boxWbRS[i] * invBS).clamp(0.0, 1.0) : guideR[i];
      final bGS = bwbS > 1e-5 ? (boxWbGS[i] * invBS).clamp(0.0, 1.0) : guideG[i];
      final bBS = bwbS > 1e-5 ? (boxWbBS[i] * invBS).clamp(0.0, 1.0) : guideB[i];
      final bRL = bwbL > 1e-5 ? (boxWbRL[i] * invBL).clamp(0.0, 1.0) : guideR[i];
      final bGL = bwbL > 1e-5 ? (boxWbGL[i] * invBL).clamp(0.0, 1.0) : guideG[i];
      final bBL = bwbL > 1e-5 ? (boxWbBL[i] * invBL).clamp(0.0, 1.0) : guideB[i];

      final fr = fRL + (fRS - fRL) * wSF;
      final fg = fGL + (fGS - fGL) * wSF;
      final fb = fBL + (fBS - fBL) * wSF;
      final br = bRL + (bRS - bRL) * wSB;
      final bg = bGL + (bGS - bGL) * wSB;
      final bb = bBL + (bBS - bBL) * wSB;

      fgR[i] = fr;
      fgG[i] = fg;
      fgB[i] = fb;
      bgR[i] = br;
      bgG[i] = bg;
      bgB[i] = bb;

      final avail =
          (bwfL * 80.0).clamp(0.0, 1.0) * (bwbL * 80.0).clamp(0.0, 1.0);
      fbAvailability[i] = avail;

      final pv = p[i];
      final dist = (pv - 0.47).abs() / 0.45;
      final ew = dist >= 1.0 ? 0.0 : (1.0 - dist * dist) * (1.0 - dist * dist);
      edgeWeightBuf[i] = ew;

      if (avail <= 0.0 || ew <= 0.0) {
        alphaCl[i] = pv;
        continue;
      }

      // Color-line projection onto F - B separates hair strands from sky/wall gaps.
      final dR = fr - br;
      final dG = fg - bg;
      final dB = fb - bb;
      final dist2 = dR * dR + dG * dG + dB * dB;
      final sepConf = ((dist2 - 0.012) / 0.05).clamp(0.0, 1.0);
      if (sepConf <= 0.0) {
        alphaCl[i] = pv;
        continue;
      }

      final cR = guideR[i];
      final cG = guideG[i];
      final cB = guideB[i];
      final dot = (cR - br) * dR + (cG - bg) * dG + (cB - bb) * dB;
      final proj = (dot / (dist2 + 1e-4)).clamp(0.0, 1.0);

      final rErr = cR - (br + proj * dR);
      final gErr = cG - (bg + proj * dG);
      final bErr = cB - (bb + proj * dB);
      final perp2 = rErr * rErr + gErr * gErr + bErr * bErr;
      final lineConf = math.exp(-perp2 / 0.025);

      final blend = avail * ew * sepConf * lineConf * config.colorLineStrength;
      alphaCl[i] = pv * (1.0 - blend) + proj * blend;
    }

    // 4. Exact 3-Channel RGB Guided Filter (separates hair & colored/dark/outdoor
    //    backgrounds even when foreground and background share identical brightness).
    final rGf = config.guidedFilterRadius;
    final eps = config.guidedFilterEpsilon;
    final scratch = Float32List(count);

    final mIr = _boxFilter(guideR, w, h, rGf, sat);
    final mIg = _boxFilter(guideG, w, h, rGf, sat);
    final mIb = _boxFilter(guideB, w, h, rGf, sat);
    final mp = _boxFilter(alphaCl, w, h, rGf, sat);

    Float32List covBox(Float32List a, Float32List b) {
      for (var i = 0; i < count; i++) {
        scratch[i] = a[i] * b[i];
      }
      return _boxFilter(scratch, w, h, rGf, sat);
    }

    final cRR = covBox(guideR, guideR);
    final cRG = covBox(guideR, guideG);
    final cRB = covBox(guideR, guideB);
    final cGG = covBox(guideG, guideG);
    final cGB = covBox(guideG, guideB);
    final cBB = covBox(guideB, guideB);

    final cRp = covBox(guideR, alphaCl);
    final cGp = covBox(guideG, alphaCl);
    final cBp = covBox(guideB, alphaCl);

    final arBuf = Float32List(count);
    final agBuf = Float32List(count);
    final abBuf = Float32List(count);
    final bBuf = Float32List(count);

    for (var i = 0; i < count; i++) {
      final mr = mIr[i];
      final mg = mIg[i];
      final mb = mIb[i];
      final mpp = mp[i];

      final vrr = cRR[i] - mr * mr + eps;
      final vrg = cRG[i] - mr * mg;
      final vrb = cRB[i] - mr * mb;
      final vgg = cGG[i] - mg * mg + eps;
      final vgb = cGB[i] - mg * mb;
      final vbb = cBB[i] - mb * mb + eps;

      final crp = cRp[i] - mr * mpp;
      final cgp = cGp[i] - mg * mpp;
      final cbp = cBp[i] - mb * mpp;

      // Symmetric 3x3 adjugate inverse
      final a00 = vgg * vbb - vgb * vgb;
      final a01 = vgb * vrb - vrg * vbb;
      final a02 = vrg * vgb - vgg * vrb;
      final a11 = vrr * vbb - vrb * vrb;
      final a12 = vrg * vrb - vrr * vgb;
      final a22 = vrr * vgg - vrg * vrg;
      final invDet = 1.0 / (vrr * a00 + vrg * a01 + vrb * a02 + 1e-12);

      final ar = (a00 * crp + a01 * cgp + a02 * cbp) * invDet;
      final ag = (a01 * crp + a11 * cgp + a12 * cbp) * invDet;
      final ab = (a02 * crp + a12 * cgp + a22 * cbp) * invDet;

      arBuf[i] = ar;
      agBuf[i] = ag;
      abBuf[i] = ab;
      bBuf[i] = mpp - ar * mr - ag * mg - ab * mb;
    }

    final meanAr = _boxFilter(arBuf, w, h, rGf, sat);
    final meanAg = _boxFilter(agBuf, w, h, rGf, sat);
    final meanAb = _boxFilter(abBuf, w, h, rGf, sat);
    final meanB = _boxFilter(bBuf, w, h, rGf, sat);

    final refinedAlpha = Float32List(count);
    final floorCut = config.alphaFloorCut;
    final invSpan = 1.0 / math.max(0.1, config.alphaSpan);
    final gfWeight = config.guidedFilterEdgeWeight;

    for (var i = 0; i < count; i++) {
      final q = (meanAr[i] * guideR[i] +
              meanAg[i] * guideG[i] +
              meanAb[i] * guideB[i] +
              meanB[i])
          .clamp(0.0, 1.0);
      final wGf = gfWeight * edgeWeightBuf[i];
      final merged = alphaCl[i] * (1.0 - wGf) + q * wGf;
      refinedAlpha[i] = ((merged - floorCut) * invSpan).clamp(0.0, 1.0);
    }

    return AlphaRefinementMaps(
      width: w,
      height: h,
      refinedAlpha: refinedAlpha,
      meanAr: meanAr,
      meanAg: meanAg,
      meanAb: meanAb,
      meanB: meanB,
      fgR: fgR,
      fgG: fgG,
      fgB: fgB,
      bgR: bgR,
      bgG: bgG,
      bgB: bgB,
      fbAvailability: fbAvailability,
      config: config,
    );
  }

  /// Catmull-Rom bicubic upsampling from `(srcW, srcH)` to `(dstW, dstH)`.
  static Float32List upsampleBicubic(
    Float32List src,
    int srcW,
    int srcH,
    int dstW,
    int dstH,
  ) =>
      _upsampleBicubic(src, srcW, srcH, dstW, dstH);

  static Float32List _upsampleBicubic(
    Float32List src,
    int srcW,
    int srcH,
    int dstW,
    int dstH,
  ) {
    final dst = Float32List(dstW * dstH);
    if (srcW == dstW && srcH == dstH) {
      dst.setAll(0, src);
      return dst;
    }

    final scaleX = srcW / dstW;
    final scaleY = srcH / dstH;
    final maxX = srcW - 1;
    final maxY = srcH - 1;

    final xIdx0 = Int32List(dstW);
    final xIdx1 = Int32List(dstW);
    final xIdx2 = Int32List(dstW);
    final xIdx3 = Int32List(dstW);
    final xW0 = Float32List(dstW);
    final xW1 = Float32List(dstW);
    final xW2 = Float32List(dstW);
    final xW3 = Float32List(dstW);

    for (var x = 0; x < dstW; x++) {
      final sx = ((x + 0.5) * scaleX - 0.5).clamp(0.0, maxX.toDouble());
      final ix = sx.floor();
      final t = sx - ix;
      xIdx0[x] = ix - 1 < 0 ? 0 : ix - 1;
      xIdx1[x] = ix;
      xIdx2[x] = ix + 1 > maxX ? maxX : ix + 1;
      xIdx3[x] = ix + 2 > maxX ? maxX : ix + 2;

      final t2 = t * t;
      final t3 = t2 * t;
      xW0[x] = -0.5 * t + t2 - 0.5 * t3;
      xW1[x] = 1.0 - 2.5 * t2 + 1.5 * t3;
      xW2[x] = 0.5 * t + 2.0 * t2 - 1.5 * t3;
      xW3[x] = -0.5 * t2 + 0.5 * t3;
    }

    for (var y = 0; y < dstH; y++) {
      final sy = ((y + 0.5) * scaleY - 0.5).clamp(0.0, maxY.toDouble());
      final iy = sy.floor();
      final t = sy - iy;
      final y0 = (iy - 1 < 0 ? 0 : iy - 1) * srcW;
      final y1 = iy * srcW;
      final y2 = (iy + 1 > maxY ? maxY : iy + 1) * srcW;
      final y3 = (iy + 2 > maxY ? maxY : iy + 2) * srcW;

      final t2 = t * t;
      final t3 = t2 * t;
      final wy0 = -0.5 * t + t2 - 0.5 * t3;
      final wy1 = 1.0 - 2.5 * t2 + 1.5 * t3;
      final wy2 = 0.5 * t + 2.0 * t2 - 1.5 * t3;
      final wy3 = -0.5 * t2 + 0.5 * t3;

      final dstRow = y * dstW;
      for (var x = 0; x < dstW; x++) {
        final i0 = xIdx0[x];
        final i1 = xIdx1[x];
        final i2 = xIdx2[x];
        final i3 = xIdx3[x];
        final wx0 = xW0[x];
        final wx1 = xW1[x];
        final wx2 = xW2[x];
        final wx3 = xW3[x];

        final r0 = src[y0 + i0] * wx0 +
            src[y0 + i1] * wx1 +
            src[y0 + i2] * wx2 +
            src[y0 + i3] * wx3;
        final r1 = src[y1 + i0] * wx0 +
            src[y1 + i1] * wx1 +
            src[y1 + i2] * wx2 +
            src[y1 + i3] * wx3;
        final r2 = src[y2 + i0] * wx0 +
            src[y2 + i1] * wx1 +
            src[y2 + i2] * wx2 +
            src[y2 + i3] * wx3;
        final r3 = src[y3 + i0] * wx0 +
            src[y3 + i1] * wx1 +
            src[y3 + i2] * wx2 +
            src[y3 + i3] * wx3;

        final val = r0 * wy0 + r1 * wy1 + r2 * wy2 + r3 * wy3;
        dst[dstRow + x] = val < 0.0 ? 0.0 : (val > 1.0 ? 1.0 : val);
      }
    }
    return dst;
  }

  /// O(1)-per-pixel box filter using a 2D summed-area table (`sat`).
  Float32List _boxFilter(
    Float32List src,
    int w,
    int h,
    int r,
    Float64List sat,
  ) =>
      _boxFilterStatic(src, w, h, r, sat);

  static Float32List _boxFilterStatic(
    Float32List src,
    int w,
    int h,
    int r,
    Float64List sat,
  ) {
    final stride = w + 1;
    for (var x = 0; x < stride; x++) {
      sat[x] = 0.0;
    }
    for (var y = 0; y < h; y++) {
      final satRow = (y + 1) * stride;
      final prevRow = y * stride;
      final srcRow = y * w;
      sat[satRow] = 0.0;
      var rowSum = 0.0;
      for (var x = 0; x < w; x++) {
        rowSum += src[srcRow + x];
        sat[satRow + x + 1] = sat[prevRow + x + 1] + rowSum;
      }
    }

    final dst = Float32List(w * h);
    for (var y = 0; y < h; y++) {
      final y0 = y - r < 0 ? 0 : y - r;
      final y1 = y + r + 1 > h ? h : y + r + 1;
      final ySpan = y1 - y0;
      final s0 = y0 * stride;
      final s1 = y1 * stride;
      final dstRow = y * w;

      for (var x = 0; x < w; x++) {
        final x0 = x - r < 0 ? 0 : x - r;
        final x1 = x + r + 1 > w ? w : x + r + 1;
        final sum = sat[s1 + x1] - sat[s0 + x1] - sat[s1 + x0] + sat[s0 + x0];
        final area = ySpan * (x1 - x0);
        dst[dstRow + x] = (sum / area).toDouble();
      }
    }
    return dst;
  }
}
