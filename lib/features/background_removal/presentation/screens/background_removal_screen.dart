import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:image_picker/image_picker.dart';

import '../providers/background_removal_providers.dart';
import '../widgets/background_preview.dart';
import '../widgets/before_after_slider.dart';
import '../widgets/image_picker_widget.dart';
import '../widgets/processing_indicator.dart';

/// Main studio screen for offline MODNet portrait background removal.
class BackgroundRemovalScreen extends ConsumerWidget {
  const BackgroundRemovalScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final state = ref.watch(backgroundRemovalControllerProvider);
    final controller = ref.read(backgroundRemovalControllerProvider.notifier);
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    ref.listen<BackgroundRemovalState>(
      backgroundRemovalControllerProvider,
      (prev, next) {
        if (next.statusMessage != null &&
            next.statusMessage != prev?.statusMessage) {
          ScaffoldMessenger.of(context)
            ..hideCurrentSnackBar()
            ..showSnackBar(
              SnackBar(
                content: Text(next.statusMessage!),
                behavior: SnackBarBehavior.floating,
              ),
            );
        }
      },
    );

    return Scaffold(
      appBar: AppBar(
        title: const Text('AI Background Remover'),
        centerTitle: false,
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 8),
            child: _ModelStatusBadge(
              isReady: state.isModelReady,
              isLoading: state.isModelLoading,
            ),
          ),
          if (state.hasSelection && !state.isProcessing)
            IconButton(
              tooltip: 'New Photo',
              onPressed: controller.reset,
              icon: const Icon(Icons.refresh_rounded),
            ),
        ],
      ),
      body: SafeArea(
        child: Column(
          children: [
            if (state.errorMessage != null)
              _ErrorBanner(
                message: state.errorMessage!,
                onRetry: state.hasSelection
                    ? controller.removeBackground
                    : controller.initializeModel,
                onDismiss: controller.dismissFeedback,
              ),
            Expanded(
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16),
                child: _buildCanvas(context, state, controller),
              ),
            ),
            _buildBottomControls(context, state, controller, colors),
          ],
        ),
      ),
    );
  }

  Widget _buildCanvas(
    BuildContext context,
    BackgroundRemovalState state,
    BackgroundRemovalController controller,
  ) {
    if (!state.hasSelection) {
      return Center(
        child: SingleChildScrollView(
          child: ImagePickerWidget(
            onPickGallery: () => controller.pickImage(ImageSource.gallery),
            onPickCamera: () => controller.pickImage(ImageSource.camera),
            enabled: !state.isProcessing,
          ),
        ),
      );
    }

    final result = state.result;
    final colors = Theme.of(context).colorScheme;

    return Column(
      children: [
        if (result != null) ...[
          Padding(
            padding: const EdgeInsets.only(bottom: 8),
            child: Row(
              children: [
                SegmentedButton<bool>(
                  segments: const [
                    ButtonSegment(
                      value: true,
                      icon: Icon(Icons.compare_rounded, size: 18),
                      label: Text('Compare'),
                    ),
                    ButtonSegment(
                      value: false,
                      icon: Icon(Icons.layers_outlined, size: 18),
                      label: Text('Cutout'),
                    ),
                  ],
                  selected: {state.showComparisonSlider},
                  onSelectionChanged: (values) {
                    controller.setComparisonMode(values.first);
                  },
                ),
                const Spacer(),
                IconButton.filledTonal(
                  tooltip: 'Switch Photo',
                  onPressed: state.isBusy
                      ? null
                      : () => controller.pickImage(ImageSource.gallery),
                  icon: const Icon(Icons.photo_library_outlined),
                ),
              ],
            ),
          ),
        ],
        Expanded(
          child: Container(
            width: double.infinity,
            decoration: BoxDecoration(
              color: colors.surfaceContainerLow,
              borderRadius: BorderRadius.circular(20),
              border: Border.all(
                color: colors.outlineVariant.withValues(alpha: 0.5),
              ),
            ),
            clipBehavior: Clip.antiAlias,
            child: Stack(
              fit: StackFit.expand,
              children: [
                if (result != null)
                  state.showComparisonSlider
                      ? BeforeAfterSlider(
                          originalBytes: result.originalPreviewBytes,
                          cutoutBytes: result.cutoutPreviewBytes,
                          backgroundOption: state.selectedBackground,
                        )
                      : CutoutBackgroundPreview(
                          cutoutBytes: result.cutoutPreviewBytes,
                          backgroundOption: state.selectedBackground,
                        )
                else
                  ZoomableCanvas(
                    key: ValueKey(state.selectedImagePath),
                    showHint: !state.isProcessing,
                    child: Image.file(
                      File(state.selectedImagePath!),
                      fit: BoxFit.contain,
                      cacheWidth: 1600,
                      filterQuality: FilterQuality.medium,
                      errorBuilder: (context, error, stackTrace) => Center(
                        child: Text('Unable to display selected image: $error'),
                      ),
                    ),
                  ),
                if (state.isProcessing)
                  ColoredBox(
                    color: Colors.black.withValues(alpha: 0.35),
                    child: Center(
                      child: ProcessingIndicator(
                        stage: state.stage,
                        progress: state.progress,
                      ),
                    ),
                  ),
              ],
            ),
          ),
        ),
        if (result != null) ...[
          const SizedBox(height: 10),
          MetricsSummaryBar(metrics: result.metrics),
        ],
      ],
    );
  }

  Widget _buildBottomControls(
    BuildContext context,
    BackgroundRemovalState state,
    BackgroundRemovalController controller,
    ColorScheme colors,
  ) {
    if (!state.hasSelection) {
      return const SizedBox(height: 16);
    }

    final result = state.result;

    return Container(
      padding: const EdgeInsets.fromLTRB(16, 12, 16, 16),
      decoration: BoxDecoration(
        color: colors.surface,
        border: Border(
          top: BorderSide(color: colors.outlineVariant.withValues(alpha: 0.4)),
        ),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (result == null) ...[
            SizedBox(
              width: double.infinity,
              child: FilledButton.icon(
                onPressed: state.isProcessing
                    ? null
                    : controller.removeBackground,
                style: FilledButton.styleFrom(
                  padding: const EdgeInsets.symmetric(vertical: 15),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(14),
                  ),
                ),
                icon: const Icon(Icons.auto_fix_high_rounded),
                label: Text(
                  state.isProcessing
                      ? 'Removing Background...'
                      : 'Remove Background',
                ),
              ),
            ),
            const SizedBox(height: 10),
            ImagePickerWidget(
              isCompact: true,
              enabled: !state.isProcessing,
              onPickGallery: () => controller.pickImage(ImageSource.gallery),
              onPickCamera: () => controller.pickImage(ImageSource.camera),
            ),
          ] else ...[
            BackgroundColorStrip(
              selected: state.selectedBackground,
              onSelect: controller.selectBackground,
            ),
            const SizedBox(height: 10),
            Row(
              children: [
                Expanded(
                  flex: 2,
                  child: FilledButton.icon(
                    onPressed: state.isBusy
                        ? null
                        : () => controller.saveTransparentPng(),
                    style: FilledButton.styleFrom(
                      padding: const EdgeInsets.symmetric(vertical: 14),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(14),
                      ),
                    ),
                    icon: state.isSaving
                        ? const SizedBox(
                            width: 18,
                            height: 18,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                        : const Icon(Icons.download_rounded),
                    label: Text(
                      state.isSaving ? 'Saving...' : 'Save Transparent PNG',
                    ),
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: Builder(
                    builder: (btnContext) => FilledButton.tonalIcon(
                      onPressed: state.isBusy
                          ? null
                          : () {
                              final box =
                                  btnContext.findRenderObject() as RenderBox?;
                              final origin = box != null
                                  ? box.localToGlobal(Offset.zero) & box.size
                                  : null;
                              controller.shareProcessedImage(
                                shareOrigin: origin,
                                applySelectedBackground:
                                    !state.selectedBackground.isTransparent,
                              );
                            },
                      style: FilledButton.styleFrom(
                        padding: const EdgeInsets.symmetric(vertical: 14),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(14),
                        ),
                      ),
                      icon: state.isSharing
                          ? const SizedBox(
                              width: 18,
                              height: 18,
                              child: CircularProgressIndicator(strokeWidth: 2),
                            )
                          : const Icon(Icons.share_rounded),
                      label: const Text('Share'),
                    ),
                  ),
                ),
              ],
            ),
            if (!state.selectedBackground.isTransparent) ...[
              const SizedBox(height: 8),
              SizedBox(
                width: double.infinity,
                child: OutlinedButton.icon(
                  onPressed: state.isBusy
                      ? null
                      : () => controller.saveTransparentPng(
                            applySelectedBackground: true,
                          ),
                  icon: const Icon(Icons.format_color_fill_rounded, size: 18),
                  label: Text(
                    'Save with ${state.selectedBackground.label} Background',
                  ),
                ),
              ),
            ],
          ],
        ],
      ),
    );
  }
}

class _ModelStatusBadge extends StatelessWidget {
  const _ModelStatusBadge({
    required this.isReady,
    required this.isLoading,
  });

  final bool isReady;
  final bool isLoading;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final Color bg = isReady
        ? Colors.green.withValues(alpha: 0.14)
        : colors.surfaceContainerHighest;
    final Color fg = isReady ? Colors.green.shade800 : colors.onSurfaceVariant;

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(20),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (isLoading)
            const SizedBox(
              width: 12,
              height: 12,
              child: CircularProgressIndicator(strokeWidth: 2),
            )
          else
            Icon(
              isReady ? Icons.offline_bolt_rounded : Icons.hourglass_empty,
              size: 14,
              color: fg,
            ),
          const SizedBox(width: 5),
          Text(
            isReady ? 'Offline AI' : (isLoading ? 'Loading AI' : 'MODNet'),
            style: TextStyle(
              fontSize: 12,
              fontWeight: FontWeight.w600,
              color: fg,
            ),
          ),
        ],
      ),
    );
  }
}

class _ErrorBanner extends StatelessWidget {
  const _ErrorBanner({
    required this.message,
    required this.onRetry,
    required this.onDismiss,
  });

  final String message;
  final VoidCallback onRetry;
  final VoidCallback onDismiss;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Container(
      margin: const EdgeInsets.fromLTRB(16, 4, 16, 10),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
      decoration: BoxDecoration(
        color: colors.errorContainer,
        borderRadius: BorderRadius.circular(14),
      ),
      child: Row(
        children: [
          Icon(Icons.error_outline_rounded, color: colors.onErrorContainer),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              message,
              style: TextStyle(
                color: colors.onErrorContainer,
                fontSize: 13,
              ),
            ),
          ),
          TextButton(
            onPressed: onRetry,
            child: const Text('Retry'),
          ),
          IconButton(
            visualDensity: VisualDensity.compact,
            onPressed: onDismiss,
            icon: Icon(Icons.close, size: 18, color: colors.onErrorContainer),
          ),
        ],
      ),
    );
  }
}
