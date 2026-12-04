import React from 'react';
import { Activity, X } from 'lucide-react';
import { formatBytes } from '../engine/profilerUtils';
import { RenderStats } from '../engine/types';

interface ProfilerOverlayProps {
  stats: RenderStats;
  enableNEE: boolean;
  enableReSTIR?: boolean;
  enableDenoiser: boolean;
  fogEnabled: boolean;
  onClose: () => void;
}

export const ProfilerOverlay: React.FC<ProfilerOverlayProps> = ({
  stats,
  enableNEE,
  enableReSTIR = false,
  enableDenoiser,
  fogEnabled,
  onClose,
}) => {
  const history = stats.frameHistory;
  const maxMs = Math.max(16.6, ...history);
  const svgW = 224;
  const svgH = 38;

  const points = history
    .map((val, idx) => {
      const x = history.length > 1 ? (idx / (history.length - 1)) * svgW : svgW;
      const y = svgH - Math.min(1, val / maxMs) * (svgH - 4) - 2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const { vram } = stats;
  const hasLimit = vram.availableBytes > 0;
  const rawPct = hasLimit ? (vram.usedBytes / vram.availableBytes) * 100 : 0;
  const barPercent = hasLimit ? Math.max(2, Math.min(100, rawPct)) : 0;
  const pctLabel = rawPct >= 10 ? rawPct.toFixed(0) : rawPct.toFixed(1);
  const barFillClass = !hasLimit
    ? 'fill-zinc-500'
    : rawPct >= 90
      ? 'fill-red-400'
      : rawPct >= 70
        ? 'fill-amber-400'
        : 'fill-emerald-400';
  const vramTooltip = hasLimit
    ? `Tracked GPU allocations vs ${vram.limitLabel.toLowerCase()} (browsers hide physical VRAM for privacy).`
    : 'Tracked GPU allocations (browser does not expose total VRAM or memory budget).';

  return (
    <div className="absolute top-3 right-3 z-20 w-64 rounded-lg bg-zinc-950/90 border border-white/10 p-3 text-xs shadow-lg pointer-events-auto">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-1.5 text-zinc-100 font-semibold">
          <Activity className="w-3.5 h-3.5 text-amber-400" />
          <span>GPU & BVH Profiler</span>
        </div>
        <button
          onClick={onClose}
          className="p-0.5 rounded text-zinc-400 hover:text-zinc-100"
          title="Hide Profiler (P)"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Unboxed inline metadata summary */}
      <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-zinc-400 mb-2.5">
        <span className={stats.backend === 'webgpu' ? 'text-emerald-300 font-medium' : 'text-zinc-300'}>
          {stats.backend === 'webgpu' ? 'WebGPU' : 'WebGL2'}
        </span>
        <span aria-hidden="true">·</span>
        <span>{stats.isGpuTimer ? 'GPU Timer' : 'GPU Sync'}</span>
        <span aria-hidden="true">·</span>
        <span>
          {enableNEE
            ? stats.backend === 'webgpu' && enableReSTIR
              ? 'NEE+ReSTIR'
              : 'NEE+MIS'
            : 'BSDF'}
        </span>
        <span aria-hidden="true">·</span>
        <span>{enableDenoiser ? stats.denoiserLabel : 'Raw'}</span>
        {fogEnabled && (
          <>
            <span aria-hidden="true">·</span>
            <span>Fog</span>
          </>
        )}
      </div>

      {/* 60-frame sparkline */}
      <div className="mb-2.5 rounded bg-black/40 border border-white/5 p-1.5">
        <div className="flex items-center justify-between text-[10px] text-zinc-400 font-mono mb-1">
          <span>Frame Time</span>
          <span className="text-amber-300 tabular-nums">{stats.totalFrameMs.toFixed(2)} ms</span>
        </div>
        <svg width={svgW} height={svgH} className="w-full overflow-visible">
          <line
            x1="0"
            y1={svgH - (16.6 / maxMs) * (svgH - 4) - 2}
            x2={svgW}
            y2={svgH - (16.6 / maxMs) * (svgH - 4) - 2}
            stroke="rgba(255,255,255,0.12)"
            strokeDasharray="2 2"
          />
          {history.length > 1 && (
            <polyline
              fill="none"
              stroke="#f59e0b"
              strokeWidth="1.5"
              strokeLinejoin="round"
              points={points}
            />
          )}
        </svg>
      </div>

      {/* Pass Timings */}
      <div className="space-y-1 font-mono text-[11px] border-t border-white/10 pt-2 mb-2">
        <div className="flex justify-between">
          <span className="text-zinc-400">Trace Pass</span>
          <span className="text-zinc-100 tabular-nums">{stats.traceMs.toFixed(2)} ms</span>
        </div>
        <div className="flex justify-between">
          <span className="text-zinc-400">{stats.denoiserLabel} Denoise</span>
          <span className="text-cyan-300 tabular-nums">{stats.denoiseMs.toFixed(2)} ms</span>
        </div>
        <div className="flex justify-between">
          <span className="text-zinc-400">Display Pass</span>
          <span className="text-zinc-300 tabular-nums">{stats.displayMs.toFixed(2)} ms</span>
        </div>
        <div className="flex justify-between">
          <span className="text-zinc-400">Throughput</span>
          <span className="text-amber-300 tabular-nums">
            {(stats.raysPerSecond / 1e6).toFixed(2)} MRays/s
          </span>
        </div>
      </div>

      {/* VRAM Usage */}
      <div
        className="border-t border-white/10 pt-2 mb-2 font-mono text-[11px]"
        title={vramTooltip}
      >
        <div className="flex items-center justify-between gap-2 mb-1">
          <span className="text-zinc-400">VRAM</span>
          <span className="text-zinc-100 tabular-nums text-right">
            {formatBytes(vram.usedBytes)} /{' '}
            {hasLimit ? `${formatBytes(vram.availableBytes)} (${pctLabel}%)` : 'N/A'}
          </span>
        </div>
        <svg
          viewBox="0 0 100 4"
          preserveAspectRatio="none"
          className="w-full h-1.5 rounded-full overflow-hidden mb-1.5"
          aria-label="VRAM utilization"
        >
          <rect x="0" y="0" width="100" height="4" className="fill-white/10" />
          {barPercent > 0 && (
            <rect x="0" y="0" width={barPercent} height="4" className={barFillClass} />
          )}
        </svg>
        <div className="grid grid-cols-2 gap-x-2 gap-y-0.5 text-[10px] text-zinc-400">
          <div className="flex justify-between">
            <span>Targets</span>
            <span className="text-zinc-300 tabular-nums">
              {formatBytes(vram.breakdown.renderTargetsBytes)}
            </span>
          </div>
          <div className="flex justify-between">
            <span>ReSTIR</span>
            <span className="text-zinc-300 tabular-nums">
              {formatBytes(vram.breakdown.restirBytes)}
            </span>
          </div>
          <div className="flex justify-between">
            <span>Textures</span>
            <span className="text-zinc-300 tabular-nums">
              {formatBytes(vram.breakdown.texturesEnvBytes)}
            </span>
          </div>
          <div className="flex justify-between">
            <span>BVH/Mesh</span>
            <span className="text-zinc-300 tabular-nums">
              {formatBytes(vram.breakdown.sceneGeometryBytes)}
            </span>
          </div>
        </div>
      </div>

      {/* SAH BVH Diagnostics */}
      <div className="space-y-1 font-mono text-[11px] border-t border-white/10 pt-2">
        <div className="flex justify-between">
          <span className="text-zinc-400">Prims / Tris / Nodes</span>
          <span className="text-zinc-200 tabular-nums">
            {stats.primitiveCount} / {stats.triangleCount.toLocaleString()} / {stats.nodeCount.toLocaleString()}
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-zinc-400">SAH Cost / Depth</span>
          <span className="text-zinc-200">
            {stats.sahCost.toFixed(1)} / {stats.maxDepth}
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-zinc-400">Avg Leaf / Lights</span>
          <span className="text-zinc-200">
            {stats.avgLeafTriangles.toFixed(1)} tris / {stats.lightCount}
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-zinc-400">SAH Build</span>
          <span className="text-zinc-200">{stats.bvhTimeMs.toFixed(1)} ms</span>
        </div>
      </div>
    </div>
  );
};
