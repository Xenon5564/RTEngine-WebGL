import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Camera,
  CloudFog,
  Eye,
  Focus,
  Globe,
  ImagePlus,
  Pause,
  Play,
  RotateCcw,
  Sliders,
  Sparkles,
  Sun,
  X,
  Zap,
} from 'lucide-react';
import {
  clampCustomResolution,
  MAX_RENDER_DIM,
  MIN_RENDER_DIM,
  RESOLUTION_PRESET_OPTIONS,
} from '../engine/resolutionUtils';
import {
  PreferredBackendType,
  RenderSettings,
  RenderStats,
  ResolutionPreset,
  SceneObject,
  ToneMapperType,
  ViewType,
} from '../engine/types';
import { CollapsibleSection, TooltipSlider } from './InspectorPrimitives';
import { MaterialPresetLibrary, RtmatFeedback } from './MaterialPresetLibrary';
import { CustomMaterialPreset } from '../engine/customPresetStore';

interface RenderSettingsPanelProps {
  settings: RenderSettings;
  stats: RenderStats;
  isPaused: boolean;
  selectedObject: SceneObject | null;
  customPresets: CustomMaterialPreset[];
  maxTextureSize?: number;
  backendNotice?: string | null;
  hdriLoading?: boolean;
  hdriError?: string | null;
  onApplyMaterialPreset: (objectId: string, patch: Partial<SceneObject>) => void;
  onApplyCustomPreset: (objectId: string, preset: CustomMaterialPreset) => void;
  onExportRtmat: (objectId: string) => void;
  onImportRtmat: (file: File) => Promise<boolean>;
  onDeleteCustomPreset: (presetId: string) => void;
  rtmatBusy?: boolean;
  rtmatFeedback?: RtmatFeedback | null;
  onDismissRtmatFeedback?: () => void;
  onTogglePause: () => void;
  onResetAccumulator: () => void;
  onResetCamera: () => void;
  onUpdateSettings: (patch: Partial<RenderSettings>, resetAccum?: boolean) => void;
  onUploadHDRI: (file: File) => void;
  onClearHDRI: () => void;
}

const VIEW_MODES: { id: ViewType; label: string; keyHint: string }[] = [
  { id: 0, label: 'Color Graded', keyHint: '1' },
  { id: 1, label: 'Noise Map', keyHint: '2' },
  { id: 2, label: 'Sample Prob', keyHint: '3' },
  { id: 3, label: 'Normals', keyHint: '4' },
  { id: 4, label: 'Albedo Aux', keyHint: '5' },
];

export const RenderSettingsPanel: React.FC<RenderSettingsPanelProps> = ({
  settings,
  stats,
  isPaused,
  selectedObject,
  customPresets,
  maxTextureSize = MAX_RENDER_DIM,
  backendNotice = null,
  hdriLoading = false,
  hdriError = null,
  onApplyMaterialPreset,
  onApplyCustomPreset,
  onExportRtmat,
  onImportRtmat,
  onDeleteCustomPreset,
  rtmatBusy,
  rtmatFeedback,
  onDismissRtmatFeedback,
  onTogglePause,
  onResetAccumulator,
  onResetCamera,
  onUpdateSettings,
  onUploadHDRI,
  onClearHDRI,
}) => {
  const hdriInputRef = useRef<HTMLInputElement>(null);
  const [draftWidth, setDraftWidth] = useState(String(settings.customResolution[0]));
  const [draftHeight, setDraftHeight] = useState(String(settings.customResolution[1]));

  useEffect(() => {
    setDraftWidth(String(settings.customResolution[0]));
    setDraftHeight(String(settings.customResolution[1]));
  }, [settings.customResolution]);

  const handleHdriFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) onUploadHDRI(file);
    e.target.value = '';
  };

  const handleApplyCustomResolution = (e?: React.FormEvent) => {
    e?.preventDefault();
    const parsedW = parseInt(draftWidth, 10);
    const parsedH = parseInt(draftHeight, 10);
    const clamped = clampCustomResolution(
      Number.isFinite(parsedW) ? parsedW : settings.customResolution[0],
      Number.isFinite(parsedH) ? parsedH : settings.customResolution[1],
      maxTextureSize
    );
    setDraftWidth(String(clamped[0]));
    setDraftHeight(String(clamped[1]));
    onUpdateSettings({ resolutionPreset: 'custom', customResolution: clamped }, true);
  };

  const maxAllowedDim = Math.max(MIN_RENDER_DIM, Math.min(MAX_RENDER_DIM, maxTextureSize));

  return (
    <aside className="w-80 shrink-0 bg-zinc-950 border-l border-zinc-800/80 flex flex-col h-full overflow-y-auto p-3 space-y-4">
      {/* Transport & Profiler */}
      <div className="space-y-2 pb-3 border-b border-zinc-800/80">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold text-zinc-300 flex items-center gap-1.5">
            <Sliders className="w-3.5 h-3.5 text-amber-500" />
            Render Manager
          </span>
          <span className="text-[11px] font-mono tabular-nums text-zinc-400">
            {stats.resolution[0]}×{stats.resolution[1]}
          </span>
        </div>

        <div className="grid grid-cols-3 gap-1.5">
          <button
            type="button"
            onClick={onTogglePause}
            className={`flex items-center justify-center gap-1 py-1.5 rounded text-xs font-medium border transition-colors whitespace-nowrap shrink-0 ${
              isPaused
                ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300 hover:bg-emerald-500/25'
                : 'bg-zinc-900 border-zinc-700 text-zinc-200 hover:bg-zinc-800'
            }`}
          >
            {isPaused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
            {isPaused ? 'Resume' : 'Pause'}
          </button>

          <button
            type="button"
            onClick={onResetAccumulator}
            className="flex items-center justify-center gap-1 py-1.5 rounded text-xs font-medium bg-zinc-900 border border-zinc-700 text-zinc-200 hover:bg-zinc-800 whitespace-nowrap shrink-0"
            title="Clear Accumulator"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>

          <button
            type="button"
            onClick={() => onUpdateSettings({ showProfiler: !settings.showProfiler }, false)}
            className={`flex items-center justify-center gap-1 py-1.5 rounded text-xs font-medium border transition-colors whitespace-nowrap shrink-0 ${
              settings.showProfiler
                ? 'bg-amber-500/20 border-amber-500/50 text-amber-200'
                : 'bg-zinc-900 border-zinc-700 text-zinc-300 hover:bg-zinc-800'
            }`}
            title="Toggle GPU Profiler HUD (P)"
          >
            <Activity className="w-3.5 h-3.5" />
            Profiler
          </button>
        </div>

        <div className="pt-1 space-y-1">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-zinc-400">Graphics Backend</span>
            <span
              className={`font-mono text-[10px] ${
                stats.backend === 'webgpu' ? 'text-emerald-300' : 'text-amber-300'
              }`}
            >
              Active: {stats.backend === 'webgpu' ? 'WebGPU' : 'WebGL2'}
            </span>
          </div>
          <select
            aria-label="Graphics Backend"
            value={settings.preferredBackend}
            onChange={(e) =>
              onUpdateSettings(
                { preferredBackend: e.target.value as PreferredBackendType },
                true
              )
            }
            className="w-full bg-zinc-900 border border-zinc-800 rounded px-2 py-1 text-xs text-zinc-200 focus:outline-none focus:border-amber-500"
          >
            <option value="auto">Auto (WebGPU + Fallback)</option>
            <option value="webgpu">WebGPU Compute</option>
            <option value="webgl2">WebGL2</option>
          </select>
          {backendNotice && (
            <div className="text-[10px] text-zinc-400 leading-snug">{backendNotice}</div>
          )}
        </div>
      </div>

      {/* Quick Material Preset Library */}
      <div className="pb-3 border-b border-zinc-800/80">
        <MaterialPresetLibrary
          selectedObject={selectedObject}
          customPresets={customPresets}
          onApplyPreset={onApplyMaterialPreset}
          onApplyCustomPreset={onApplyCustomPreset}
          onExportRtmat={onExportRtmat}
          onImportRtmat={onImportRtmat}
          onDeleteCustomPreset={onDeleteCustomPreset}
          rtmatBusy={rtmatBusy}
          rtmatFeedback={rtmatFeedback}
          onDismissFeedback={onDismissRtmatFeedback}
        />
      </div>

      {/* Sampling & Denoiser */}
      <div className="space-y-2.5 pb-3 border-b border-zinc-800/80">
        <span className="text-xs font-semibold text-zinc-300 flex items-center gap-1.5">
          <Zap className="w-3.5 h-3.5 text-amber-500" />
          Sampling & Denoiser
        </span>

        <label className="flex items-center justify-between text-[11px] cursor-pointer">
          <span className="text-zinc-300">Next Event Estimation (NEE + MIS)</span>
          <input
            type="checkbox"
            checked={settings.enableNEE}
            onChange={(e) => onUpdateSettings({ enableNEE: e.target.checked }, true)}
            className="accent-amber-500"
          />
        </label>

        <label
          className={`flex items-center justify-between text-[11px] ${
            stats.backend === 'webgpu' && settings.enableNEE
              ? 'cursor-pointer'
              : 'cursor-not-allowed opacity-50'
          }`}
          title="Spatiotemporal reservoir resampling for direct lights & environment (WebGPU + NEE)"
        >
          <span className="text-zinc-300">
            ReSTIR Direct Resampling{stats.backend !== 'webgpu' ? ' (WebGPU)' : ''}
          </span>
          <input
            type="checkbox"
            checked={settings.enableReSTIR}
            disabled={stats.backend !== 'webgpu' || !settings.enableNEE}
            onChange={(e) => onUpdateSettings({ enableReSTIR: e.target.checked }, true)}
            className="accent-amber-500"
          />
        </label>

        <label className="flex items-center justify-between text-[11px] cursor-pointer">
          <span className="text-zinc-300">
            {stats.backend === 'webgpu' ? 'SVGF Variance Denoiser' : 'A-Trous Spatial Denoiser'}
          </span>
          <input
            type="checkbox"
            checked={settings.enableDenoiser}
            onChange={(e) => onUpdateSettings({ enableDenoiser: e.target.checked }, false)}
            className="accent-amber-500"
          />
        </label>

        {settings.enableDenoiser && (
          <TooltipSlider
            label="Denoiser Strength"
            tooltip="Edge-stopping bilateral filter strength for smoothing Monte Carlo noise while preserving sharp edges."
            value={settings.denoiserStrength}
            min={0.2}
            max={2.0}
            step={0.05}
            decimals={2}
            onChange={(denoiserStrength) =>
              onUpdateSettings({ denoiserStrength }, false)
            }
          />
        )}

        <label className="flex items-center justify-between text-[11px] cursor-pointer pt-1 border-t border-zinc-800/60">
          <span className="text-zinc-300">Tinted Glass Shadows</span>
          <input
            type="checkbox"
            checked={settings.glassCausticsEnabled}
            onChange={(e) => onUpdateSettings({ glassCausticsEnabled: e.target.checked }, true)}
            className="accent-amber-500"
          />
        </label>

        <label className="flex items-center justify-between text-[11px] cursor-pointer pt-1 border-t border-zinc-800/60">
          <span className="text-zinc-300">Temporal Motion Reprojection</span>
          <input
            type="checkbox"
            checked={settings.temporalReprojection}
            onChange={(e) => onUpdateSettings({ temporalReprojection: e.target.checked }, false)}
            className="accent-amber-500"
          />
        </label>

        <div className="space-y-1">
          <span className="text-[11px] text-zinc-400 block">Moving Preview Scale</span>
          <div className="grid grid-cols-3 gap-1">
            {([1, 0.75, 0.5] as const).map((scale) => (
              <button
                key={scale}
                type="button"
                onClick={() => onUpdateSettings({ interactivePreviewScale: scale }, false)}
                className={`py-1 rounded text-[11px] font-mono tabular-nums border transition-colors whitespace-nowrap shrink-0 ${
                  settings.interactivePreviewScale === scale
                    ? 'bg-amber-500/20 border-amber-500/50 text-amber-200'
                    : 'bg-zinc-900 border-zinc-800 text-zinc-300 hover:bg-zinc-800'
                }`}
              >
                {scale === 1 ? 'Off 1×' : `${scale}×`}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Volumetric Fog Around Player */}
      <div className="space-y-2.5 pb-3 border-b border-zinc-800/80">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold text-zinc-300 flex items-center gap-1.5">
            <CloudFog className="w-3.5 h-3.5 text-amber-500" />
            Player Volumetric Fog
          </span>
          <input
            type="checkbox"
            aria-label="Enable Player Volumetric Fog"
            checked={settings.fogEnabled}
            onChange={(e) => onUpdateSettings({ fogEnabled: e.target.checked }, true)}
            className="accent-amber-500"
          />
        </div>

        {settings.fogEnabled && (
          <div className="space-y-2.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-zinc-400">Fog Scatter Tint</span>
              <input
                type="color"
                aria-label="Fog Scatter Tint"
                value={settings.fogColor}
                onChange={(e) => onUpdateSettings({ fogColor: e.target.value }, true)}
                className="w-7 h-5 rounded cursor-pointer bg-transparent border border-zinc-700"
              />
            </div>

            <TooltipSlider
              label="Fog Density"
              tooltip="Extinction coefficient controlling how quickly haze scatters and attenuates light."
              value={settings.fogDensity}
              min={0.002}
              max={0.25}
              step={0.002}
              decimals={3}
              onChange={(fogDensity) => onUpdateSettings({ fogDensity }, true)}
            />

            <TooltipSlider
              label="Radius Around Player"
              tooltip="Maximum spherical distance from the camera where volumetric fog participates."
              value={settings.fogRadius}
              min={2}
              max={35}
              step={0.5}
              suffix="m"
              onChange={(fogRadius) => onUpdateSettings({ fogRadius }, true)}
            />

            <TooltipSlider
              label="Height Falloff"
              tooltip="Exponential vertical thinning rate so mist stays denser near the ground."
              value={settings.fogHeightFalloff}
              min={0}
              max={0.8}
              step={0.02}
              onChange={(fogHeightFalloff) => onUpdateSettings({ fogHeightFalloff }, true)}
            />

            <TooltipSlider
              label="Anisotropy (Mie Halos)"
              tooltip="Henyey-Greenstein phase direction: higher values create bright forward halos around lights."
              value={settings.fogAnisotropy}
              min={-0.75}
              max={0.85}
              step={0.05}
              onChange={(fogAnisotropy) => onUpdateSettings({ fogAnisotropy }, true)}
            />
          </div>
        )}
      </div>

      {/* Buffer View (Keys 1-5) */}
      <div className="space-y-2 pb-3 border-b border-zinc-800/80">
        <span className="text-xs font-semibold text-zinc-300 flex items-center gap-1.5">
          <Eye className="w-3.5 h-3.5 text-amber-500" />
          Buffer View
        </span>
        <div className="grid grid-cols-2 gap-1.5">
          {VIEW_MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => onUpdateSettings({ viewType: m.id }, false)}
              className={`flex items-center justify-between px-2 py-1.5 rounded text-[11px] border whitespace-nowrap ${
                settings.viewType === m.id
                  ? 'bg-amber-500/15 border-amber-500/50 text-amber-200'
                  : 'bg-zinc-900/70 border-zinc-800 text-zinc-300 hover:bg-zinc-900'
              }`}
            >
              <span className="truncate">{m.label}</span>
              <span className="text-[10px] text-zinc-500 font-mono ml-1">{m.keyHint}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Path Tracer Resolution & Ray Budget */}
      <div className="space-y-3 pb-3 border-b border-zinc-800/80">
        <span className="text-xs font-semibold text-zinc-300 block">Path Tracer Settings</span>

        <div className="space-y-1.5">
          <span className="text-[11px] text-zinc-400 block">Render Resolution</span>
          <select
            aria-label="Render Resolution"
            value={settings.resolutionPreset}
            onChange={(e) =>
              onUpdateSettings(
                { resolutionPreset: e.target.value as ResolutionPreset },
                true
              )
            }
            className="w-full bg-zinc-900 border border-zinc-800 rounded px-2 py-1 text-xs text-zinc-200 focus:outline-none focus:border-amber-500"
          >
            {RESOLUTION_PRESET_OPTIONS.map((opt) => (
              <option key={opt.id} value={opt.id}>
                {opt.label}
              </option>
            ))}
          </select>

          {settings.resolutionPreset === 'custom' && (
            <form
              onSubmit={handleApplyCustomResolution}
              className="p-2 rounded bg-zinc-900/70 border border-zinc-800 space-y-2"
            >
              <div className="grid grid-cols-2 gap-1.5">
                <label className="flex items-center bg-zinc-950 border border-zinc-800 rounded px-1.5 py-1 text-[11px] focus-within:border-amber-500">
                  <span className="text-zinc-500 mr-1 font-mono">W</span>
                  <input
                    type="number"
                    aria-label="Custom Width"
                    min={MIN_RENDER_DIM}
                    max={maxAllowedDim}
                    step={1}
                    value={draftWidth}
                    onChange={(e) => setDraftWidth(e.target.value)}
                    className="w-full bg-transparent text-zinc-200 font-mono tabular-nums focus:outline-none text-right"
                  />
                </label>
                <label className="flex items-center bg-zinc-950 border border-zinc-800 rounded px-1.5 py-1 text-[11px] focus-within:border-amber-500">
                  <span className="text-zinc-500 mr-1 font-mono">H</span>
                  <input
                    type="number"
                    aria-label="Custom Height"
                    min={MIN_RENDER_DIM}
                    max={maxAllowedDim}
                    step={1}
                    value={draftHeight}
                    onChange={(e) => setDraftHeight(e.target.value)}
                    className="w-full bg-transparent text-zinc-200 font-mono tabular-nums focus:outline-none text-right"
                  />
                </label>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] text-zinc-500 font-mono">
                  {MIN_RENDER_DIM}–{maxAllowedDim}px
                </span>
                <button
                  type="submit"
                  className="px-2.5 py-1 rounded text-[11px] font-medium bg-amber-500/20 border border-amber-500/50 text-amber-200 hover:bg-amber-500/30 whitespace-nowrap shrink-0"
                >
                  Apply
                </button>
              </div>
            </form>
          )}
        </div>

        <TooltipSlider
          label="Max Bounces"
          tooltip="Maximum light reflection/refraction depth per path before Russian roulette termination."
          value={settings.bounces}
          min={1}
          max={32}
          step={1}
          onChange={(bounces) => onUpdateSettings({ bounces })}
        />

        <TooltipSlider
          label="Rays Per Pixel"
          tooltip="Number of Monte Carlo samples traced per pixel on every animation frame."
          value={settings.raysPerPixel}
          min={1}
          max={8}
          step={1}
          onChange={(raysPerPixel) => onUpdateSettings({ raysPerPixel })}
        />

        <TooltipSlider
          label="Adaptive Noise Floor"
          tooltip="Stops spending extra samples on pixels whose estimated variance falls below this threshold."
          value={settings.noiseFloor}
          min={0.005}
          max={0.2}
          step={0.005}
          decimals={3}
          onChange={(noiseFloor) => onUpdateSettings({ noiseFloor })}
        />
      </div>

      {/* Collapsible Environment & Sky */}
      <CollapsibleSection
        title="Environment & Sky"
        icon={<Globe className="w-3.5 h-3.5 text-amber-500 shrink-0" />}
        defaultOpen={true}
        className="pb-3 border-b border-zinc-800/80"
      >
        <div className="space-y-1">
          <span className="text-[11px] text-zinc-400 block">Environment HDRI</span>
          <select
            aria-label="Environment HDRI"
            value={settings.environmentPreset}
            onChange={(e) =>
              onUpdateSettings(
                { environmentPreset: e.target.value as RenderSettings['environmentPreset'] },
                true
              )
            }
            className="w-full bg-zinc-900 border border-zinc-800 rounded px-2 py-1 text-xs text-zinc-200 focus:outline-none focus:border-amber-500"
          >
            <option value="nishita">Nishita Physical Sky</option>
            <option value="studio">Studio Softbox</option>
            <option value="sunset">Golden Sunset</option>
            <option value="night">Moonlit Night</option>
            <option value="dark">Dark Enclosure</option>
            <option value="custom">Custom HDRI Map</option>
          </select>
        </div>

        <div className="space-y-2 pt-0.5">
          <input
            ref={hdriInputRef}
            type="file"
            accept=".hdr,.rgbe,.png,.jpg,.jpeg,.webp"
            onChange={handleHdriFile}
            className="hidden"
          />
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => hdriInputRef.current?.click()}
              disabled={hdriLoading}
              className="flex-1 min-w-0 flex items-center justify-center gap-1.5 px-2 py-1.5 rounded text-[11px] font-medium bg-zinc-900 border border-zinc-700 text-zinc-200 hover:bg-zinc-800 whitespace-nowrap shrink-0 disabled:opacity-50"
            >
              <ImagePlus className="w-3.5 h-3.5 text-amber-400 shrink-0" />
              <span className="truncate">
                {hdriLoading
                  ? 'Decoding HDRI...'
                  : settings.customHdriName
                    ? settings.customHdriName
                    : 'Upload HDRI (.hdr / Image)'}
              </span>
            </button>
            {settings.customHdriName && (
              <button
                type="button"
                onClick={onClearHDRI}
                title="Clear Custom HDRI"
                aria-label="Clear Custom HDRI"
                className="p-1.5 rounded bg-zinc-900 border border-zinc-700 text-zinc-400 hover:text-red-400 shrink-0"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
          {hdriError && (
            <div className="text-[11px] text-red-400">{hdriError}</div>
          )}
          {settings.environmentPreset === 'custom' && (
            <TooltipSlider
              label="HDRI Rotation"
              tooltip="Spins the spherical environment map horizontally around the vertical world axis."
              value={settings.hdriRotation}
              min={0}
              max={360}
              step={2}
              suffix="°"
              onChange={(hdriRotation) => onUpdateSettings({ hdriRotation }, true)}
            />
          )}
        </div>

        {settings.environmentPreset === 'nishita' && (
          <div className="space-y-2.5 pt-1.5 border-t border-zinc-800/60">
            <span className="text-[11px] font-semibold text-zinc-300 flex items-center gap-1.5">
              <Sun className="w-3.5 h-3.5 text-amber-400" />
              Physical Sun & Atmosphere
            </span>
            <TooltipSlider
              label="Sun Elevation"
              tooltip="Vertical angle of the sun above the horizon, shifting sky warmth and shadow length."
              value={settings.sunElevation}
              min={-5}
              max={88}
              step={1}
              suffix="°"
              onChange={(sunElevation) => onUpdateSettings({ sunElevation }, true)}
            />
            <TooltipSlider
              label="Sun Azimuth"
              tooltip="Compass direction of the sun around the horizon."
              value={settings.sunAzimuth}
              min={0}
              max={360}
              step={2}
              suffix="°"
              onChange={(sunAzimuth) => onUpdateSettings({ sunAzimuth }, true)}
            />
            <TooltipSlider
              label="Atmospheric Turbidity"
              tooltip="Haze and aerosol scattering in the atmosphere: low is crisp blue, high is dusty/golden."
              value={settings.skyTurbidity}
              min={1.2}
              max={10}
              step={0.1}
              onChange={(skyTurbidity) => onUpdateSettings({ skyTurbidity }, true)}
            />
            <TooltipSlider
              label="Sun Intensity"
              tooltip="Direct solar disc radiance multiplier for hard outdoor sunlight and shadows."
              value={settings.sunIntensity}
              min={0.2}
              max={5}
              step={0.1}
              onChange={(sunIntensity) => onUpdateSettings({ sunIntensity }, true)}
            />
          </div>
        )}

        <TooltipSlider
          label="Environment Intensity"
          tooltip="Global brightness multiplier for sky and HDRI ambient illumination."
          value={settings.environmentMapIntensity}
          min={0}
          max={3}
          step={0.05}
          decimals={2}
          onChange={(environmentMapIntensity) =>
            onUpdateSettings({ environmentMapIntensity })
          }
        />

        <TooltipSlider
          label="Ambient IOR"
          tooltip="Refractive index of the surrounding medium (1.0 for air, 1.33 for underwater)."
          value={settings.ambientIOR}
          min={0.8}
          max={1.6}
          step={0.01}
          decimals={2}
          onChange={(ambientIOR) => onUpdateSettings({ ambientIOR })}
        />
      </CollapsibleSection>

      {/* Post-Processing & Color Grading (Live, preserves accumulated samples) */}
      <div className="space-y-2.5 pb-3 border-b border-zinc-800/80">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold text-zinc-300 flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-amber-500" />
            Post-Processing & Grading
          </span>
        </div>

        <TooltipSlider
          label="Exposure"
          tooltip="Photographic exposure compensation in EV stops applied before tone mapping."
          value={settings.exposure}
          min={-4}
          max={4}
          step={0.1}
          suffix=" EV"
          onChange={(exposure) => onUpdateSettings({ exposure }, false)}
        />

        <div className="space-y-1">
          <span className="text-[11px] text-zinc-400 block">Tone Mapper</span>
          <select
            aria-label="Tone Mapper"
            value={settings.toneMapper}
            onChange={(e) =>
              onUpdateSettings({ toneMapper: e.target.value as ToneMapperType }, false)
            }
            className="w-full bg-zinc-900 border border-zinc-800 rounded px-2 py-1 text-xs text-zinc-200 focus:outline-none focus:border-amber-500"
          >
            <option value="aces">ACES Filmic</option>
            <option value="agx">AgX Punchy</option>
            <option value="reinhard">Reinhard</option>
          </select>
        </div>

        <label className="flex items-center justify-between text-[11px] cursor-pointer pt-1">
          <span className="text-zinc-300">HDR Bloom Glow</span>
          <input
            type="checkbox"
            checked={settings.bloomEnabled}
            onChange={(e) => onUpdateSettings({ bloomEnabled: e.target.checked }, false)}
            className="accent-amber-500"
          />
        </label>

        {settings.bloomEnabled && (
          <>
            <TooltipSlider
              label="Bloom Intensity"
              tooltip="Strength of soft optical glow bled from bright HDR highlights."
              value={settings.bloomIntensity}
              min={0}
              max={1.5}
              step={0.02}
              decimals={2}
              onChange={(bloomIntensity) => onUpdateSettings({ bloomIntensity }, false)}
            />
            <TooltipSlider
              label="Bloom Threshold"
              tooltip="Minimum linear HDR brightness required before highlights contribute to bloom."
              value={settings.bloomThreshold}
              min={0.2}
              max={4.0}
              step={0.05}
              decimals={2}
              onChange={(bloomThreshold) => onUpdateSettings({ bloomThreshold }, false)}
            />
          </>
        )}

        <TooltipSlider
          label="Contrast"
          tooltip="Midtone S-curve contrast adjustment applied after tone mapping."
          value={settings.contrast}
          min={0.6}
          max={1.6}
          step={0.02}
          decimals={2}
          onChange={(contrast) => onUpdateSettings({ contrast }, false)}
        />

        <TooltipSlider
          label="Saturation"
          tooltip="Color vibrancy multiplier from monochrome (0) to vivid (2)."
          value={settings.saturation}
          min={0}
          max={2.0}
          step={0.02}
          decimals={2}
          onChange={(saturation) => onUpdateSettings({ saturation }, false)}
        />

        <TooltipSlider
          label="Temperature"
          tooltip="White-balance shift from cool cyan-blue (-1) to warm amber (+1)."
          value={settings.temperature}
          min={-1}
          max={1}
          step={0.02}
          decimals={2}
          onChange={(temperature) => onUpdateSettings({ temperature }, false)}
        />

        <TooltipSlider
          label="Vignette"
          tooltip="Natural optical darkening toward the corners of the frame."
          value={settings.vignette}
          min={0}
          max={1}
          step={0.02}
          decimals={2}
          onChange={(vignette) => onUpdateSettings({ vignette }, false)}
        />
      </div>

      {/* Collapsible Camera & Lens Settings */}
      <CollapsibleSection
        title="Camera & Lens"
        icon={<Camera className="w-3.5 h-3.5 text-amber-500 shrink-0" />}
        defaultOpen={true}
        className="pb-3"
        rightSlot={
          <button
            type="button"
            onClick={onResetCamera}
            className="text-[11px] text-zinc-400 hover:text-amber-300 underline whitespace-nowrap shrink-0"
          >
            Reset View
          </button>
        }
      >
        <TooltipSlider
          label="Field of View"
          tooltip="Vertical camera lens viewing angle in degrees (narrow telephoto to wide angle)."
          value={settings.fieldOfView}
          min={15}
          max={110}
          step={1}
          suffix="°"
          onChange={(fieldOfView) => onUpdateSettings({ fieldOfView })}
        />

        <TooltipSlider
          label="Aperture Size (DoF)"
          tooltip="Physical lens opening radius controlling depth-of-field background blur (0 = pinhole)."
          value={settings.apertureSize}
          min={0}
          max={0.4}
          step={0.005}
          decimals={3}
          onChange={(apertureSize) => onUpdateSettings({ apertureSize })}
        />

        <div className="flex items-center justify-between text-[11px]">
          <span className="text-zinc-400 flex items-center gap-1">
            <Focus className="w-3 h-3" /> Auto-Focus Center
          </span>
          <input
            type="checkbox"
            aria-label="Auto-Focus Center"
            checked={settings.autoFocus}
            onChange={(e) => onUpdateSettings({ autoFocus: e.target.checked })}
            className="accent-amber-500"
          />
        </div>

        <TooltipSlider
          label="Focus Distance"
          tooltip="Distance from the lens where objects appear tack-sharp in depth of field."
          value={settings.focusDistance}
          min={0.5}
          max={25}
          step={0.1}
          suffix="m"
          onChange={(focusDistance) =>
            onUpdateSettings({ focusDistance, autoFocus: false })
          }
        />

        <div className="space-y-1">
          <span className="text-[11px] text-zinc-400 block">Aperture Blades (Bokeh Shape)</span>
          <div className="grid grid-cols-4 gap-1">
            {([0, 5, 6, 8] as const).map((blades) => (
              <button
                key={blades}
                type="button"
                onClick={() => onUpdateSettings({ apertureBlades: blades })}
                className={`py-1 rounded text-[11px] font-mono tabular-nums border transition-colors whitespace-nowrap shrink-0 ${
                  settings.apertureBlades === blades
                    ? 'bg-amber-500/20 border-amber-500/50 text-amber-200'
                    : 'bg-zinc-900 border-zinc-800 text-zinc-300 hover:bg-zinc-800'
                }`}
              >
                {blades === 0 ? 'Circle' : `${blades}`}
              </button>
            ))}
          </div>
        </div>

        {settings.apertureBlades > 0 && (
          <TooltipSlider
            label="Blade Rotation"
            tooltip="Rotates the polygonal iris bokeh blades in screen space."
            value={settings.apertureRotation}
            min={0}
            max={360}
            step={5}
            suffix="°"
            onChange={(apertureRotation) => onUpdateSettings({ apertureRotation })}
          />
        )}

        <TooltipSlider
          label="Chromatic Aberration"
          tooltip="Lateral RGB channel fringing toward frame edges caused by lens dispersion."
          value={settings.chromaticAberration}
          min={0}
          max={1}
          step={0.02}
          decimals={2}
          onChange={(chromaticAberration) =>
            onUpdateSettings({ chromaticAberration }, false)
          }
        />

        <TooltipSlider
          label="Lens Distortion"
          tooltip="Applies optical barrel (positive) or pincushion (negative) wide-angle lens curvature."
          value={settings.lensDistortion}
          min={-0.25}
          max={0.25}
          step={0.01}
          decimals={2}
          onChange={(lensDistortion) =>
            onUpdateSettings({ lensDistortion }, false)
          }
        />
      </CollapsibleSection>
    </aside>
  );
};
