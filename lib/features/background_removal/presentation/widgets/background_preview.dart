import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../../domain/entities/background_option.dart';
import '../../domain/entities/matting_metrics.dart';

/// Renders either a classic transparency checkerboard or a solid color fill.
class BackgroundLayer extends StatelessWidget {
  const BackgroundLayer({
    super.key,
    required this.option,
  });

  final BackgroundOption option;

  @override
  Widget build(BuildContext context) {
    if (option.color != null) {
      return ColoredBox(color: option.color!);
    }
    return const CustomPaint(
      painter: CheckerboardPainter(),
      child: SizedBox.expand(),
    );
  }
}

/// Draws a crisp checkerboard grid representing alpha transparency.
class CheckerboardPainter extends CustomPainter {
  const CheckerboardPainter({
    this.squareSize = 12.0,
    this.lightColor = const Color(0xFFF3F4F6),
    this.darkColor = const Color(0xFFD1D5DB),
  });

  final double squareSize;
  final Color lightColor;
  final Color darkColor;

  @override
  void paint(Canvas canvas, Size size) {
    final lightPaint = Paint()..color = lightColor;
    final darkPaint = Paint()..color = darkColor;

    canvas.drawRect(Offset.zero & size, lightPaint);

    final cols = (size.width / squareSize).ceil();
    final rows = (size.height / squareSize).ceil();
    for (var r = 0; r < rows; r++) {
      for (var c = 0; c < cols; c++) {
        if ((r + c).isOdd) {
          canvas.drawRect(
            Rect.fromLTWH(
              c * squareSize,
              r * squareSize,
              squareSize,
              squareSize,
            ),
            darkPaint,
          );
        }
      }
    }
  }

  @override
  bool shouldRepaint(covariant CheckerboardPainter oldDelegate) {
    return oldDelegate.squareSize != squareSize ||
        oldDelegate.lightColor != lightColor ||
        oldDelegate.darkColor != darkColor;
  }
}

/// Pure cutout preview widget rendered over checkerboard or solid background
/// with pinch-to-zoom, pan, and double-tap zoom support.
class CutoutBackgroundPreview extends StatelessWidget {
  const CutoutBackgroundPreview({
    super.key,
    required this.cutoutBytes,
    required this.backgroundOption,
  });

  final Uint8List cutoutBytes;
  final BackgroundOption backgroundOption;

  @override
  Widget build(BuildContext context) {
    return ZoomableCanvas(
      child: Stack(
        fit: StackFit.expand,
        children: [
          BackgroundLayer(option: backgroundOption),
          Image.memory(
            cutoutBytes,
            fit: BoxFit.contain,
            gaplessPlayback: true,
            filterQuality: FilterQuality.high,
          ),
        ],
      ),
    );
  }
}

/// Interactive pinch-to-zoom, pan, and double-tap zoom wrapper for photo previews.
class ZoomableCanvas extends StatefulWidget {
  const ZoomableCanvas({
    super.key,
    required this.child,
    this.showHint = false,
  });

  final Widget child;
  final bool showHint;

  @override
  State<ZoomableCanvas> createState() => _ZoomableCanvasState();
}

class _ZoomableCanvasState extends State<ZoomableCanvas> {
  final TransformationController _controller = TransformationController();
  double _scale = 1.0;
  Offset? _doubleTapLocalPos;

  @override
  void initState() {
    super.initState();
    _controller.addListener(_onTransformChanged);
  }

  @override
  void dispose() {
    _controller.removeListener(_onTransformChanged);
    _controller.dispose();
    super.dispose();
  }

  void _onTransformChanged() {
    final nextScale = _controller.value.getMaxScaleOnAxis();
    if ((nextScale - _scale).abs() > 0.01) {
      setState(() {
        _scale = nextScale;
      });
    }
  }

  void _resetZoom() {
    _controller.value = Matrix4.identity();
  }

  void _handleDoubleTap() {
    if (_scale > 1.05) {
      _resetZoom();
      return;
    }
    const targetScale = 2.5;
    final pos = _doubleTapLocalPos ?? Offset.zero;
    final tx = -pos.dx * (targetScale - 1.0);
    final ty = -pos.dy * (targetScale - 1.0);
    _controller.value = Matrix4.identity()
      ..translateByDouble(tx, ty, 0.0, 1.0)
      ..scaleByDouble(targetScale, targetScale, 1.0, 1.0);
  }

  @override
  Widget build(BuildContext context) {
    final isZoomed = _scale > 1.05;

    return Stack(
      fit: StackFit.expand,
      children: [
        GestureDetector(
          onDoubleTapDown: (d) => _doubleTapLocalPos = d.localPosition,
          onDoubleTap: _handleDoubleTap,
          child: InteractiveViewer(
            transformationController: _controller,
            minScale: 1.0,
            maxScale: 6.0,
            boundaryMargin: const EdgeInsets.all(48),
            child: widget.child,
          ),
        ),
        if (isZoomed)
          Positioned(
            bottom: 12,
            right: 12,
            child: ActionChip(
              avatar: const Icon(Icons.zoom_out_map_rounded, size: 16),
              label: Text('${_scale.toStringAsFixed(1)}× • Reset'),
              onPressed: _resetZoom,
            ),
          )
        else if (widget.showHint)
          Positioned(
            bottom: 10,
            right: 10,
            child: IgnorePointer(
              child: Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: 10,
                  vertical: 5,
                ),
                decoration: BoxDecoration(
                  color: Colors.black.withValues(alpha: 0.52),
                  borderRadius: BorderRadius.circular(16),
                ),
                child: const Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(Icons.pinch_rounded, size: 14, color: Colors.white),
                    SizedBox(width: 5),
                    Text(
                      'Pinch or double-tap to zoom',
                      style: TextStyle(color: Colors.white, fontSize: 11),
                    ),
                  ],
                ),
              ),
            ),
          ),
      ],
    );
  }
}

/// Horizontal selector strip for switching checkerboard or solid background colors.
class BackgroundColorStrip extends StatelessWidget {
  const BackgroundColorStrip({
    super.key,
    required this.selected,
    required this.onSelect,
  });

  final BackgroundOption selected;
  final ValueChanged<BackgroundOption> onSelect;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return SizedBox(
      height: 52,
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        padding: const EdgeInsets.symmetric(horizontal: 16),
        itemCount: BackgroundOption.presets.length,
        separatorBuilder: (_, _) => const SizedBox(width: 10),
        itemBuilder: (context, index) {
          final option = BackgroundOption.presets[index];
          final isSelected = option.id == selected.id;
          return Tooltip(
            message: option.label,
            child: InkWell(
              onTap: () => onSelect(option),
              borderRadius: BorderRadius.circular(24),
              child: Container(
                width: 40,
                height: 40,
                margin: const EdgeInsets.symmetric(vertical: 6),
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  border: Border.all(
                    color: isSelected ? colors.primary : colors.outlineVariant,
                    width: isSelected ? 3 : 1.5,
                  ),
                ),
                child: ClipOval(
                  child: option.color != null
                      ? ColoredBox(color: option.color!)
                      : const CustomPaint(
                          painter: CheckerboardPainter(squareSize: 7),
                        ),
                ),
              ),
            ),
          );
        },
      ),
    );
  }
}

/// Compact summary badge displaying output resolution and processing time.
class MetricsSummaryBar extends StatelessWidget {
  const MetricsSummaryBar({
    super.key,
    required this.metrics,
  });

  final MattingMetrics metrics;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: BoxDecoration(
        color: colors.surfaceContainerHighest.withValues(alpha: 0.65),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Wrap(
        spacing: 12,
        runSpacing: 4,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: [
          _MetricChip(
            icon: Icons.high_quality_outlined,
            label:
                '${metrics.resolutionLabel} (${metrics.megapixels.toStringAsFixed(1)} MP)',
          ),
          _MetricChip(
            icon: Icons.speed_rounded,
            label: '${metrics.totalMs} ms (AI ${metrics.inferenceMs} ms)',
          ),
          _MetricChip(
            icon: Icons.memory_rounded,
            label: metrics.executionProvider,
          ),
          _MetricChip(
            icon: Icons.save_alt_rounded,
            label: 'PNG ${metrics.outputSizeMb.toStringAsFixed(1)} MB',
          ),
        ],
      ),
    );
  }
}

class _MetricChip extends StatelessWidget {
  const _MetricChip({
    required this.icon,
    required this.label,
  });

  final IconData icon;
  final String label;

  @override
  Widget build(BuildContext context) {
    final style = Theme.of(context).textTheme.labelSmall?.copyWith(
          fontWeight: FontWeight.w600,
        );
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Icon(icon, size: 14),
        const SizedBox(width: 4),
        Text(label, style: style),
      ],
    );
  }
}
