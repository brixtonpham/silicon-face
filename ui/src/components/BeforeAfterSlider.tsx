import { useCallback, useEffect, useRef, useState } from 'react';
import * as stylex from '@stylexjs/stylex';
import { MoveHorizontal } from 'lucide-react';
import { Badge } from '@astryxdesign/core/Badge';
import { Card } from '@astryxdesign/core/Card';
import { Icon } from '@astryxdesign/core/Icon';
import { Spinner } from '@astryxdesign/core/Spinner';
import { HStack } from '@astryxdesign/core/Stack';
import { Text } from '@astryxdesign/core/Text';
import { MediaTheme } from '@astryxdesign/core/theme';

const styles = stylex.create({
  stage: {
    position: 'relative',
    display: 'inline-block',
    maxWidth: '100%',
    maxHeight: '100%',
    borderRadius: 'var(--radius-container)',
    overflow: 'hidden',
    userSelect: 'none',
    touchAction: 'none',
    backgroundColor: 'var(--color-background-card)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border)',
    boxShadow: 'var(--shadow-med)',
    lineHeight: 0,
  },
  img: {
    display: 'block',
    maxWidth: '100%',
    maxHeight: '72vh',
    width: 'auto',
    height: 'auto',
    objectFit: 'contain',
    pointerEvents: 'none',
  },
  beforeLayer: {
    position: 'absolute',
    inset: 0,
    overflow: 'hidden',
    pointerEvents: 'none',
  },
  beforeImg: {
    width: '100%',
    height: '100%',
    objectFit: 'contain',
    display: 'block',
    pointerEvents: 'none',
  },
  dividerLine: {
    position: 'absolute',
    top: 0,
    bottom: 0,
    width: '2px',
    marginInlineStart: '-1px',
    backgroundColor: 'var(--color-on-dark)',
    boxShadow: 'var(--shadow-low)',
    cursor: 'ew-resize',
    zIndex: 4,
    outline: 'none',
    ':focus-visible': {
      outlineWidth: 'var(--focus-outline-width)',
      outlineStyle: 'var(--focus-outline-style)',
      outlineColor: 'var(--focus-outline-color)',
      outlineOffset: 'var(--focus-outline-offset)',
    },
  },
  handle: {
    position: 'absolute',
    top: '50%',
    left: '50%',
    transform: 'translate(-50%, -50%)',
    width: '34px',
    height: '34px',
    borderRadius: 'var(--radius-full)',
    backgroundColor: 'var(--color-background-surface)',
    color: 'var(--color-text-primary)',
    borderWidth: '1px',
    borderStyle: 'solid',
    borderColor: 'var(--color-border-emphasized)',
    boxShadow: 'var(--shadow-med)',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    cursor: 'ew-resize',
  },
  cornerLeft: {
    position: 'absolute',
    top: 'var(--spacing-3)',
    insetInlineStart: 'var(--spacing-3)',
    zIndex: 3,
    pointerEvents: 'none',
  },
  cornerRight: {
    position: 'absolute',
    top: 'var(--spacing-3)',
    insetInlineEnd: 'var(--spacing-3)',
    zIndex: 3,
    pointerEvents: 'none',
  },
  loadingVeil: {
    position: 'absolute',
    inset: 0,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'var(--color-overlay)',
    zIndex: 5,
    pointerEvents: 'none',
  },
});

interface BeforeAfterSliderProps {
  beforeUrl: string;
  afterUrl: string | null;
  beforeLabel?: string;
  afterLabel?: string;
  isLoading?: boolean;
  showCompare?: boolean;
}

export function BeforeAfterSlider({
  beforeUrl,
  afterUrl,
  beforeLabel = 'Original',
  afterLabel = 'Silicon-Face',
  isLoading = false,
  showCompare = true,
}: BeforeAfterSliderProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [percent, setPercent] = useState(50);
  const [dragging, setDragging] = useState(false);

  const updateFromClientX = useCallback((clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const next = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    setPercent(next);
  }, []);

  useEffect(() => {
    if (!dragging) return;
    const onMove = (e: PointerEvent) => updateFromClientX(e.clientX);
    const onUp = () => setDragging(false);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [dragging, updateFromClientX]);

  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setPercent((p) => Math.max(0, p - 5));
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      setPercent((p) => Math.min(100, p + 5));
    } else if (e.key === 'Home') {
      e.preventDefault();
      setPercent(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      setPercent(100);
    }
  };

  const canCompare = Boolean(afterUrl && showCompare);

  return (
    <div
      ref={containerRef}
      {...stylex.props(styles.stage)}
      onPointerDown={(e) => {
        if (!canCompare) return;
        setDragging(true);
        updateFromClientX(e.clientX);
      }}
    >
      <img
        src={afterUrl ?? beforeUrl}
        alt={afterUrl ? afterLabel : beforeLabel}
        {...stylex.props(styles.img)}
        draggable={false}
      />

      {canCompare && (
        <>
          <div
            {...stylex.props(styles.beforeLayer)}
            style={{ clipPath: `inset(0 ${100 - percent}% 0 0)` }}
          >
            <img
              src={beforeUrl}
              alt={beforeLabel}
              {...stylex.props(styles.beforeImg)}
              draggable={false}
            />
          </div>

          <div
            role="slider"
            tabIndex={0}
            aria-label="Before and after comparison wipe"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(percent)}
            onKeyDown={onKeyDown}
            {...stylex.props(styles.dividerLine)}
            style={{ left: `${percent}%` }}
            onPointerDown={(e) => {
              e.stopPropagation();
              setDragging(true);
              updateFromClientX(e.clientX);
            }}
          >
            <div {...stylex.props(styles.handle)}>
              <Icon icon={MoveHorizontal} size="sm" />
            </div>
          </div>

          <MediaTheme mode="dark">
            <div {...stylex.props(styles.cornerLeft)}>
              <Badge variant="neutral" label={beforeLabel} />
            </div>
            <div {...stylex.props(styles.cornerRight)}>
              <Badge variant="neutral" label={afterLabel} />
            </div>
          </MediaTheme>
        </>
      )}

      {isLoading && (
        <div {...stylex.props(styles.loadingVeil)}>
          <Card padding={3} elevation="med">
            <HStack gap={2} vAlign="center">
              <Spinner size="sm" />
              <Text type="label" weight="medium">
                Processing Metal swap…
              </Text>
            </HStack>
          </Card>
        </div>
      )}
    </div>
  );
}
