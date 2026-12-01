import React from 'react';
import { Activity, X } from 'lucide-react';
import { RenderStats } from '../engine/types';

interface ProfilerOverlayProps {
  stats: RenderStats;
  enableNEE: boolean;
  enableDenoiser: boolean;
  fogEnabled: boolean;
  onClose: () => void;
}

export const ProfilerOverlay: React.FC<ProfilerOverlayProps> = ({
  stats,
  enableNEE,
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
      <div className="flex items-center gap-1.5 text-[11px] text-zinc-400 mb-2.5">
        <span>{stats.isGpuTimer ? 'GPU Timer' : 'GPU Sync'}</span>
        <span aria-hidden="true">·</span>
        <span>{enableNEE ? 'NEE+MIS' : 'BSDF'}</span>
        <span aria-hidden="true">·</span>
        <span>{enableDenoiser ? 'A-Trous' : 'Raw'}</span>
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
          <span className="text-zinc-400">A-Trous Denoise</span>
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
