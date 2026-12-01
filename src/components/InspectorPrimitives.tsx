import React, { useRef, useState } from 'react';
import { ChevronDown, ChevronRight, Info } from 'lucide-react';

interface TooltipSliderProps {
  label: string;
  tooltip: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (val: number) => void;
  suffix?: string;
  decimals?: number;
}

export const TooltipSlider: React.FC<TooltipSliderProps> = ({
  label,
  tooltip,
  value,
  min,
  max,
  step,
  onChange,
  suffix = '',
  decimals,
}) => {
  const rowRef = useRef<HTMLDivElement>(null);
  const [tipPos, setTipPos] = useState<{ x: number; y: number } | null>(null);

  const displayDecimals = decimals ?? (step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3);

  const showTip = () => {
    const el = rowRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    setTipPos({
      x: Math.max(120, Math.min(window.innerWidth - 120, rect.left + rect.width * 0.5)),
      y: rect.top - 6,
    });
  };

  return (
    <div
      ref={rowRef}
      onMouseEnter={showTip}
      onMouseLeave={() => setTipPos(null)}
      title={tooltip}
      className="space-y-1 group"
    >
      <div className="flex items-center justify-between text-[11px] gap-2">
        <span className="text-zinc-400 group-hover:text-zinc-200 transition-colors flex items-center gap-1 cursor-help truncate">
          <span className="truncate">{label}</span>
          <Info className="w-2.5 h-2.5 text-zinc-600 group-hover:text-amber-400 shrink-0 transition-colors" />
        </span>
        <span className="font-mono tabular-nums text-zinc-200 shrink-0">
          {value.toFixed(displayDecimals)}
          {suffix}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-label={label}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full h-1.5 bg-zinc-800 rounded-lg appearance-none cursor-pointer accent-amber-500"
      />
      {tipPos && (
        <div
          role="tooltip"
          style={{
            left: `${tipPos.x}px`,
            top: `${tipPos.y}px`,
          }}
          className="fixed z-50 -translate-x-1/2 -translate-y-full w-56 px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-700 text-[11px] leading-snug text-zinc-200 shadow-xl pointer-events-none"
        >
          {tooltip}
        </div>
      )}
    </div>
  );
};

interface ToggleSwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  ariaLabel: string;
}

export const ToggleSwitch: React.FC<ToggleSwitchProps> = ({ checked, onChange, ariaLabel }) => (
  <button
    type="button"
    role="switch"
    aria-checked={checked}
    aria-label={ariaLabel}
    onClick={(e) => {
      e.stopPropagation();
      onChange(!checked);
    }}
    className={`relative inline-flex h-4 w-7 shrink-0 items-center rounded-full border transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-amber-500 ${
      checked
        ? 'bg-amber-500/80 border-amber-400'
        : 'bg-zinc-800 border-zinc-700 hover:border-zinc-600'
    }`}
  >
    <span
      className={`inline-block h-2.5 w-2.5 transform rounded-full bg-white transition-transform ${
        checked ? 'translate-x-3.5' : 'translate-x-0.5'
      }`}
    />
  </button>
);

interface FeatureSwitchCardProps {
  title: string;
  subtitle?: string;
  enabled: boolean;
  onToggle: (enabled: boolean) => void;
  children: React.ReactNode;
}

export const FeatureSwitchCard: React.FC<FeatureSwitchCardProps> = ({
  title,
  subtitle,
  enabled,
  onToggle,
  children,
}) => (
  <div
    className={`rounded-md border transition-colors ${
      enabled
        ? 'bg-zinc-900/60 border-zinc-700/80'
        : 'bg-zinc-900/25 border-zinc-800/70'
    }`}
  >
    <div
      onClick={() => onToggle(!enabled)}
      className="flex items-center justify-between gap-2 px-2.5 py-1.5 cursor-pointer select-none"
    >
      <div className="min-w-0">
        <div className={`text-[11px] font-medium truncate ${enabled ? 'text-zinc-100' : 'text-zinc-400'}`}>
          {title}
        </div>
        {subtitle && !enabled && (
          <div className="text-[10px] text-zinc-500 truncate">{subtitle}</div>
        )}
      </div>
      <ToggleSwitch checked={enabled} onChange={onToggle} ariaLabel={`Toggle ${title}`} />
    </div>
    {enabled && (
      <div className="px-2.5 pb-2.5 pt-2 border-t border-zinc-800/80 space-y-2.5">
        {children}
      </div>
    )}
  </div>
);

interface CollapsibleSectionProps {
  title: string;
  icon?: React.ReactNode;
  defaultOpen?: boolean;
  rightSlot?: React.ReactNode;
  className?: string;
  children: React.ReactNode;
}

export const CollapsibleSection: React.FC<CollapsibleSectionProps> = ({
  title,
  icon,
  defaultOpen = true,
  rightSlot,
  className = '',
  children,
}) => {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <div className={`space-y-2.5 ${className}`}>
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          className="flex items-center gap-1.5 text-xs font-semibold text-zinc-300 hover:text-zinc-100 transition-colors min-w-0 text-left"
        >
          {open ? (
            <ChevronDown className="w-3.5 h-3.5 text-zinc-500 shrink-0" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 text-zinc-500 shrink-0" />
          )}
          {icon}
          <span className="truncate">{title}</span>
        </button>
        {rightSlot && <div className="shrink-0">{rightSlot}</div>}
      </div>
      {open && <div className="space-y-2.5">{children}</div>}
    </div>
  );
};
