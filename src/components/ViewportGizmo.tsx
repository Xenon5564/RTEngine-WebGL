import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Copy,
  Crosshair,
  Maximize2,
  MousePointer,
  Move,
  RotateCw,
} from 'lucide-react';
import { CameraState, GizmoMode, SceneObject } from '../engine/types';
import { PathTracerGL } from '../engine/pathTracerGL';

interface ViewportGizmoProps {
  camera: CameraState;
  fieldOfView: number;
  resolution: [number, number];
  viewportSize: [number, number];
  selectedObject: SceneObject | null;
  gizmoMode: GizmoMode;
  onChangeMode: (mode: GizmoMode) => void;
  onUpdateTransform: (id: string, patch: Partial<SceneObject>) => void;
  onFrameSelected: () => void;
  onDuplicateSelected: () => void;
}

type DragAxis = 'x' | 'y' | 'z' | 'uniform';

interface ScreenPt {
  x: number;
  y: number;
  depth: number;
  visible: boolean;
}

function getContentRect(viewW: number, viewH: number, resW: number, resH: number) {
  const canvasAspect = resW / Math.max(1, resH);
  const viewAspect = viewW / Math.max(1, viewH);
  if (viewAspect > canvasAspect) {
    const contentH = viewH;
    const contentW = viewH * canvasAspect;
    return { offsetX: (viewW - contentW) * 0.5, offsetY: 0, contentW, contentH };
  }
  const contentW = viewW;
  const contentH = viewW / canvasAspect;
  return { offsetX: 0, offsetY: (viewH - contentH) * 0.5, contentW, contentH };
}

const AXIS_COLORS: Record<'x' | 'y' | 'z', string> = {
  x: '#ef4444',
  y: '#22c55e',
  z: '#3b82f6',
};

const AXIS_VECS: Record<'x' | 'y' | 'z', [number, number, number]> = {
  x: [1, 0, 0],
  y: [0, 1, 0],
  z: [0, 0, 1],
};

export const ViewportGizmo: React.FC<ViewportGizmoProps> = ({
  camera,
  fieldOfView,
  resolution,
  viewportSize,
  selectedObject,
  gizmoMode,
  onChangeMode,
  onUpdateTransform,
  onFrameSelected,
  onDuplicateSelected,
}) => {
  const [hoveredAxis, setHoveredAxis] = useState<DragAxis | null>(null);
  const [activeDragLabel, setActiveDragLabel] = useState<string | null>(null);

  const dragRef = useRef<{
    axis: DragAxis;
    mode: GizmoMode;
    objId: string;
    startClientX: number;
    startClientY: number;
    lastClientX: number;
    lastClientY: number;
    accumDelta: number;
    initialPos: [number, number, number];
    initialRot: [number, number, number];
    initialScale: [number, number, number];
    screenDirX: number;
    screenDirY: number;
    worldPerPixel: number;
    circleSign: number;
    screenRadius: number;
  } | null>(null);

  const projection = useMemo(() => {
    const [viewW, viewH] = viewportSize;
    const [resW, resH] = resolution;
    if (viewW <= 10 || viewH <= 10) return null;

    const { offsetX, offsetY, contentW, contentH } = getContentRect(viewW, viewH, resW, resH);
    const basis = PathTracerGL.getCameraBasis(camera);
    const aspect = resW / Math.max(1, resH);
    const halfPlaneH = Math.tan(((fieldOfView * Math.PI) / 180) * 0.5);
    const halfPlaneW = halfPlaneH * aspect;

    const project = (p: [number, number, number]): ScreenPt => {
      const dx = p[0] - camera.position[0];
      const dy = p[1] - camera.position[1];
      const dz = p[2] - camera.position[2];

      const zCam = dx * basis.forward[0] + dy * basis.forward[1] + dz * basis.forward[2];
      if (zCam <= 0.12) {
        return { x: 0, y: 0, depth: zCam, visible: false };
      }
      const xCam = dx * basis.right[0] + dy * basis.right[1] + dz * basis.right[2];
      const yCam = dx * basis.up[0] + dy * basis.up[1] + dz * basis.up[2];

      const sx = xCam / (zCam * halfPlaneW);
      const sy = yCam / (zCam * halfPlaneH);
      const u = sx * 0.5 + 0.5;
      const v = sy * 0.5 + 0.5;
      return {
        x: offsetX + u * contentW,
        y: offsetY + (1.0 - v) * contentH,
        depth: zCam,
        visible: true,
      };
    };

    return { project, basis, halfPlaneH, contentH };
  }, [camera, fieldOfView, resolution, viewportSize]);

  const gizmoGeometry = useMemo(() => {
    if (!selectedObject || !projection || gizmoMode === 'select') return null;

    const origin = selectedObject.position;
    const p0 = projection.project(origin);
    if (!p0.visible) return null;

    const gizmoSize = Math.max(0.3, p0.depth * projection.halfPlaneH * 0.28);

    const axes = (['x', 'y', 'z'] as const).map((axis) => {
      const vec = AXIS_VECS[axis];
      const tipWorld: [number, number, number] = [
        origin[0] + vec[0] * gizmoSize,
        origin[1] + vec[1] * gizmoSize,
        origin[2] + vec[2] * gizmoSize,
      ];
      const pTip = projection.project(tipWorld);
      const vx = pTip.x - p0.x;
      const vy = pTip.y - p0.y;
      const lenPx = Math.hypot(vx, vy);
      const dirX = lenPx > 1e-3 ? vx / lenPx : 1;
      const dirY = lenPx > 1e-3 ? vy / lenPx : 0;

      // Rotate ring points around axis
      const uAxis: [number, number, number] =
        axis === 'x' ? [0, 1, 0] : axis === 'y' ? [0, 0, 1] : [1, 0, 0];
      const vAxis: [number, number, number] =
        axis === 'x' ? [0, 0, 1] : axis === 'y' ? [1, 0, 0] : [0, 1, 0];
      const ringRadius = gizmoSize * 0.85;
      const segments = 28;
      const ringPts: string[] = [];
      let ringVisible = true;
      for (let i = 0; i <= segments; i++) {
        const theta = (i / segments) * Math.PI * 2;
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        const pt: [number, number, number] = [
          origin[0] + (uAxis[0] * c + vAxis[0] * s) * ringRadius,
          origin[1] + (uAxis[1] * c + vAxis[1] * s) * ringRadius,
          origin[2] + (uAxis[2] * c + vAxis[2] * s) * ringRadius,
        ];
        const sp = projection.project(pt);
        if (!sp.visible) {
          ringVisible = false;
          break;
        }
        ringPts.push(`${sp.x.toFixed(1)},${sp.y.toFixed(1)}`);
      }

      // Sign determines whether clockwise screen motion rotates positively around world axis
      const viewDotAxis =
        vec[0] * projection.basis.forward[0] +
        vec[1] * projection.basis.forward[1] +
        vec[2] * projection.basis.forward[2];
      const circleSign = viewDotAxis >= 0 ? 1 : -1;

      return {
        axis,
        color: AXIS_COLORS[axis],
        tip: pTip,
        lenPx,
        dirX,
        dirY,
        gizmoSize,
        ringPoints: ringVisible ? ringPts.join(' ') : '',
        circleSign,
        ringScreenRadius: Math.max(24, (ringRadius / Math.max(0.2, gizmoSize)) * Math.max(lenPx, 48)),
      };
    });

    return { p0, gizmoSize, axes };
  }, [selectedObject, projection, gizmoMode]);

  useEffect(() => {
    const reset = () => {
      if (dragRef.current) {
        dragRef.current = null;
        setActiveDragLabel(null);
      }
    };
    window.addEventListener('blur', reset);
    window.addEventListener('pointerup', reset);
    window.addEventListener('pointercancel', reset);
    return () => {
      window.removeEventListener('blur', reset);
      window.removeEventListener('pointerup', reset);
      window.removeEventListener('pointercancel', reset);
    };
  }, []);

  const startDrag = (e: React.PointerEvent<SVGElement>, axis: DragAxis) => {
    if (e.button !== 0 || !selectedObject || !gizmoGeometry || !projection) return;
    e.preventDefault();
    e.stopPropagation();
    if (typeof window !== 'undefined') {
      window.getSelection()?.removeAllRanges();
    }
    if (document.activeElement instanceof HTMLElement && document.activeElement !== document.body) {
      document.activeElement.blur();
    }
    e.currentTarget.setPointerCapture(e.pointerId);

    const axisData = axis === 'uniform' ? null : gizmoGeometry.axes.find((a) => a.axis === axis);
    const lenPx = axisData ? Math.max(12, axisData.lenPx) : 64;
    const worldPerPixel = Math.min(0.15, gizmoGeometry.gizmoSize / lenPx);

    dragRef.current = {
      axis,
      mode: gizmoMode,
      objId: selectedObject.id,
      startClientX: e.clientX,
      startClientY: e.clientY,
      lastClientX: e.clientX,
      lastClientY: e.clientY,
      accumDelta: 0,
      initialPos: [...selectedObject.position] as [number, number, number],
      initialRot: [...selectedObject.rotation] as [number, number, number],
      initialScale: [...selectedObject.scale] as [number, number, number],
      screenDirX: axisData ? axisData.dirX : 1,
      screenDirY: axisData ? axisData.dirY : -1,
      worldPerPixel,
      circleSign: axisData ? axisData.circleSign : 1,
      screenRadius: axisData ? axisData.ringScreenRadius : 56,
    };
  };

  const handleDragMove = (e: React.PointerEvent<SVGElement>) => {
    const d = dragRef.current;
    if (!d) return;
    e.preventDefault();
    e.stopPropagation();

    const dxTotal = e.clientX - d.startClientX;
    const dyTotal = e.clientY - d.startClientY;

    if (d.mode === 'translate' && d.axis !== 'uniform') {
      const axisIdx = d.axis === 'x' ? 0 : d.axis === 'y' ? 1 : 2;
      const projPx = dxTotal * d.screenDirX + dyTotal * d.screenDirY;
      const deltaWorld = projPx * d.worldPerPixel;
      const nextPos: [number, number, number] = [...d.initialPos] as [number, number, number];
      nextPos[axisIdx] = Number((d.initialPos[axisIdx] + deltaWorld).toFixed(3));
      onUpdateTransform(d.objId, { position: nextPos });
      setActiveDragLabel(
        `${d.axis.toUpperCase()} ${deltaWorld >= 0 ? '+' : ''}${deltaWorld.toFixed(2)}m`
      );
    } else if (d.mode === 'rotate' && d.axis !== 'uniform') {
      const axisIdx = d.axis === 'x' ? 0 : d.axis === 'y' ? 1 : 2;
      const stepDx = e.clientX - d.lastClientX;
      const stepDy = e.clientY - d.lastClientY;
      d.lastClientX = e.clientX;
      d.lastClientY = e.clientY;
      const degDelta = ((stepDx - stepDy) / Math.max(24, d.screenRadius)) * 90 * d.circleSign;
      d.accumDelta += degDelta;
      const nextRot: [number, number, number] = [...d.initialRot] as [number, number, number];
      nextRot[axisIdx] = Number((d.initialRot[axisIdx] + d.accumDelta).toFixed(1));
      onUpdateTransform(d.objId, { rotation: nextRot });
      setActiveDragLabel(
        `R${d.axis.toUpperCase()} ${d.accumDelta >= 0 ? '+' : ''}${d.accumDelta.toFixed(1)}°`
      );
    } else if (d.mode === 'scale') {
      const nextScale: [number, number, number] = [...d.initialScale] as [number, number, number];
      if (d.axis === 'uniform') {
        const factor = Math.max(0.05, 1.0 + (dxTotal - dyTotal) * 0.006);
        nextScale[0] = Number(Math.max(0.05, d.initialScale[0] * factor).toFixed(3));
        nextScale[1] = Number(Math.max(0.05, d.initialScale[1] * factor).toFixed(3));
        nextScale[2] = Number(Math.max(0.05, d.initialScale[2] * factor).toFixed(3));
        onUpdateTransform(d.objId, { scale: nextScale });
        setActiveDragLabel(`Scale ${factor.toFixed(2)}×`);
      } else {
        const axisIdx = d.axis === 'x' ? 0 : d.axis === 'y' ? 1 : 2;
        const projPx = dxTotal * d.screenDirX + dyTotal * d.screenDirY;
        const deltaScale = projPx * d.worldPerPixel;
        nextScale[axisIdx] = Number(Math.max(0.05, d.initialScale[axisIdx] + deltaScale).toFixed(3));
        onUpdateTransform(d.objId, { scale: nextScale });
        setActiveDragLabel(
          `S${d.axis.toUpperCase()} ${nextScale[axisIdx].toFixed(2)}`
        );
      }
    }
  };

  const endDrag = (e: React.PointerEvent<SVGElement>) => {
    if (!dragRef.current) return;
    e.preventDefault();
    e.stopPropagation();
    if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    dragRef.current = null;
    setActiveDragLabel(null);
  };

  const suppressNativeDrag = (e: React.SyntheticEvent) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const modes: { id: GizmoMode; label: string; keyHint: string; icon: React.ReactNode }[] = [
    { id: 'select', label: 'Select', keyHint: 'V', icon: <MousePointer className="w-3.5 h-3.5" /> },
    { id: 'translate', label: 'Move', keyHint: 'G', icon: <Move className="w-3.5 h-3.5" /> },
    { id: 'rotate', label: 'Rotate', keyHint: 'R', icon: <RotateCw className="w-3.5 h-3.5" /> },
    { id: 'scale', label: 'Scale', keyHint: 'X', icon: <Maximize2 className="w-3.5 h-3.5" /> },
  ];

  return (
    <>
      {/* Top-Left Floating Transform Toolbar */}
      <div
        onDragStart={suppressNativeDrag}
        className="absolute top-3 left-3 z-20 flex items-center gap-1 rounded-lg bg-zinc-950/80 backdrop-blur-md border border-white/10 p-1 shadow-lg pointer-events-auto select-none"
      >
        {modes.map((m) => {
          const active = gizmoMode === m.id;
          return (
            <button
              key={m.id}
              onClick={(e) => {
                onChangeMode(m.id);
                e.currentTarget.blur();
              }}
              title={`${m.label} (${m.keyHint})`}
              className={`flex items-center gap-1 px-2 py-1 rounded text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                active
                  ? 'bg-amber-500/20 border border-amber-500/50 text-amber-200'
                  : 'border border-transparent text-zinc-300 hover:bg-zinc-800/80 hover:text-zinc-100'
              }`}
            >
              {m.icon}
              <span>{m.label}</span>
              <span className="text-[10px] font-mono text-zinc-500">{m.keyHint}</span>
            </button>
          );
        })}

        <div className="h-4 w-px bg-white/10 mx-0.5 shrink-0" />

        <button
          onClick={(e) => {
            onFrameSelected();
            e.currentTarget.blur();
          }}
          disabled={!selectedObject}
          title="Frame Selected Object (F)"
          className="flex items-center gap-1 px-2 py-1 rounded text-[11px] font-medium text-zinc-300 hover:bg-zinc-800/80 hover:text-zinc-100 disabled:opacity-40 disabled:pointer-events-none whitespace-nowrap shrink-0"
        >
          <Crosshair className="w-3.5 h-3.5" />
          <span>Frame</span>
          <span className="text-[10px] font-mono text-zinc-500">F</span>
        </button>

        <button
          onClick={(e) => {
            onDuplicateSelected();
            e.currentTarget.blur();
          }}
          disabled={!selectedObject}
          title="Duplicate Selected Object"
          className="flex items-center gap-1 px-2 py-1 rounded text-[11px] font-medium text-zinc-300 hover:bg-zinc-800/80 hover:text-zinc-100 disabled:opacity-40 disabled:pointer-events-none whitespace-nowrap shrink-0"
        >
          <Copy className="w-3.5 h-3.5" />
          <span>Duplicate</span>
        </button>
      </div>

      {/* Projected 3D Interactive Gizmo SVG */}
      {gizmoGeometry && selectedObject && (
        <svg
          onMouseDown={suppressNativeDrag}
          onDragStart={suppressNativeDrag}
          className="absolute inset-0 w-full h-full pointer-events-none z-10 overflow-visible select-none touch-none [-webkit-user-drag:none]"
          viewBox={`0 0 ${Math.max(1, viewportSize[0])} ${Math.max(1, viewportSize[1])}`}
        >
          {gizmoMode === 'translate' &&
            gizmoGeometry.axes.map((ax) => {
              if (!ax.tip.visible || ax.lenPx < 6) return null;
              const isHot = hoveredAxis === ax.axis;
              const strokeCol = isHot ? '#fde047' : ax.color;
              const perpX = -ax.dirY;
              const perpY = ax.dirX;
              const headBaseX = ax.tip.x - ax.dirX * 11;
              const headBaseY = ax.tip.y - ax.dirY * 11;
              const arrowPts = `${ax.tip.x.toFixed(1)},${ax.tip.y.toFixed(1)} ${(headBaseX + perpX * 4.5).toFixed(1)},${(headBaseY + perpY * 4.5).toFixed(1)} ${(headBaseX - perpX * 4.5).toFixed(1)},${(headBaseY - perpY * 4.5).toFixed(1)}`;
              return (
                <g
                  key={ax.axis}
                  className="pointer-events-auto cursor-grab active:cursor-grabbing touch-none select-none [-webkit-user-drag:none]"
                  onPointerEnter={() => setHoveredAxis(ax.axis)}
                  onPointerLeave={() => setHoveredAxis(null)}
                  onMouseDown={suppressNativeDrag}
                  onDragStart={suppressNativeDrag}
                  onPointerDown={(e) => startDrag(e, ax.axis)}
                  onPointerMove={handleDragMove}
                  onPointerUp={endDrag}
                  onPointerCancel={endDrag}
                >
                  <line
                    x1={gizmoGeometry.p0.x}
                    y1={gizmoGeometry.p0.y}
                    x2={ax.tip.x}
                    y2={ax.tip.y}
                    stroke="transparent"
                    strokeWidth={16}
                  />
                  <line
                    x1={gizmoGeometry.p0.x}
                    y1={gizmoGeometry.p0.y}
                    x2={headBaseX}
                    y2={headBaseY}
                    stroke={strokeCol}
                    strokeWidth={isHot ? 3 : 2.2}
                    strokeLinecap="round"
                  />
                  <polygon points={arrowPts} fill={strokeCol} />
                </g>
              );
            })}

          {gizmoMode === 'rotate' &&
            gizmoGeometry.axes.map((ax) => {
              if (!ax.ringPoints) return null;
              const isHot = hoveredAxis === ax.axis;
              const strokeCol = isHot ? '#fde047' : ax.color;
              return (
                <g
                  key={ax.axis}
                  className="pointer-events-auto cursor-grab active:cursor-grabbing touch-none select-none [-webkit-user-drag:none]"
                  onPointerEnter={() => setHoveredAxis(ax.axis)}
                  onPointerLeave={() => setHoveredAxis(null)}
                  onMouseDown={suppressNativeDrag}
                  onDragStart={suppressNativeDrag}
                  onPointerDown={(e) => startDrag(e, ax.axis)}
                  onPointerMove={handleDragMove}
                  onPointerUp={endDrag}
                  onPointerCancel={endDrag}
                >
                  <polyline
                    points={ax.ringPoints}
                    fill="none"
                    stroke="transparent"
                    strokeWidth={14}
                  />
                  <polyline
                    points={ax.ringPoints}
                    fill="none"
                    stroke={strokeCol}
                    strokeOpacity={isHot ? 1 : 0.85}
                    strokeWidth={isHot ? 3 : 2}
                  />
                </g>
              );
            })}

          {gizmoMode === 'scale' && (
            <>
              {gizmoGeometry.axes.map((ax) => {
                if (!ax.tip.visible || ax.lenPx < 6) return null;
                const isHot = hoveredAxis === ax.axis;
                const strokeCol = isHot ? '#fde047' : ax.color;
                return (
                  <g
                    key={ax.axis}
                    className="pointer-events-auto cursor-grab active:cursor-grabbing touch-none select-none [-webkit-user-drag:none]"
                    onPointerEnter={() => setHoveredAxis(ax.axis)}
                    onPointerLeave={() => setHoveredAxis(null)}
                    onMouseDown={suppressNativeDrag}
                    onDragStart={suppressNativeDrag}
                    onPointerDown={(e) => startDrag(e, ax.axis)}
                    onPointerMove={handleDragMove}
                    onPointerUp={endDrag}
                    onPointerCancel={endDrag}
                  >
                    <line
                      x1={gizmoGeometry.p0.x}
                      y1={gizmoGeometry.p0.y}
                      x2={ax.tip.x}
                      y2={ax.tip.y}
                      stroke="transparent"
                      strokeWidth={16}
                    />
                    <line
                      x1={gizmoGeometry.p0.x}
                      y1={gizmoGeometry.p0.y}
                      x2={ax.tip.x}
                      y2={ax.tip.y}
                      stroke={strokeCol}
                      strokeWidth={isHot ? 3 : 2.2}
                    />
                    <rect
                      x={ax.tip.x - 4.5}
                      y={ax.tip.y - 4.5}
                      width={9}
                      height={9}
                      rx={1.5}
                      fill={strokeCol}
                    />
                  </g>
                );
              })}
              <g
                className="pointer-events-auto cursor-nwse-resize touch-none select-none [-webkit-user-drag:none]"
                onPointerEnter={() => setHoveredAxis('uniform')}
                onPointerLeave={() => setHoveredAxis(null)}
                onMouseDown={suppressNativeDrag}
                onDragStart={suppressNativeDrag}
                onPointerDown={(e) => startDrag(e, 'uniform')}
                onPointerMove={handleDragMove}
                onPointerUp={endDrag}
                onPointerCancel={endDrag}
              >
                <circle
                  cx={gizmoGeometry.p0.x}
                  cy={gizmoGeometry.p0.y}
                  r={12}
                  fill="transparent"
                />
                <rect
                  x={gizmoGeometry.p0.x - 6}
                  y={gizmoGeometry.p0.y - 6}
                  width={12}
                  height={12}
                  rx={2}
                  fill={hoveredAxis === 'uniform' ? '#fde047' : '#f59e0b'}
                  stroke="#09090b"
                  strokeWidth={1.5}
                />
              </g>
            </>
          )}

          {/* Pivot Center Dot (for translate & rotate) */}
          {gizmoMode !== 'scale' && (
            <circle
              className="pointer-events-none"
              cx={gizmoGeometry.p0.x}
              cy={gizmoGeometry.p0.y}
              r={4}
              fill="#f59e0b"
              stroke="#09090b"
              strokeWidth={1.5}
            />
          )}

          {/* Live Numeric Delta Readout during Drag */}
          {activeDragLabel && (
            <g
              className="pointer-events-none select-none"
              transform={`translate(${gizmoGeometry.p0.x + 14}, ${gizmoGeometry.p0.y - 16})`}
            >
              <rect
                x={0}
                y={-14}
                width={96}
                height={20}
                rx={4}
                fill="rgba(9, 9, 11, 0.88)"
                stroke="rgba(245, 158, 11, 0.5)"
                strokeWidth={1}
              />
              <text
                x={8}
                y={0}
                fill="#fde68a"
                fontSize={11}
                fontFamily="JetBrains Mono, monospace"
              >
                {activeDragLabel}
              </text>
            </g>
          )}
        </svg>
      )}
    </>
  );
};
