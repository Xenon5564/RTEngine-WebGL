import React, { useMemo, useRef, useState } from 'react';
import { Download, FileUp, Image as ImageIcon, Palette, Trash2, X } from 'lucide-react';
import { MATERIAL_PRESETS, MaterialCategory, MaterialPreset } from '../engine/materialPresets';
import { CustomMaterialPreset } from '../engine/customPresetStore';
import { resolveEffectiveMaterial } from '../engine/materialUtils';
import { SceneObject } from '../engine/types';

export type FilterTab = 'All' | MaterialCategory;

const PRIMARY_TABS: { id: FilterTab; label: string }[] = [
  { id: 'All', label: 'All' },
  { id: 'Custom', label: 'Custom' },
];

const BUILTIN_TABS: { id: FilterTab; label: string }[] = [
  { id: 'Metal', label: 'Metals' },
  { id: 'Plastic', label: 'Plastics' },
  { id: 'Glass', label: 'Glass' },
  { id: 'Stone', label: 'Stone' },
  { id: 'SSS', label: 'SSS' },
  { id: 'Natural', label: 'Natural' },
  { id: 'ClothFX', label: 'Cloth/FX' },
  { id: 'Light', label: 'Lights' },
];

export interface RtmatFeedback {
  kind: 'success' | 'error';
  message: string;
}

interface MaterialPresetLibraryProps {
  selectedObject: SceneObject | null;
  customPresets: CustomMaterialPreset[];
  onApplyPreset: (objectId: string, patch: Partial<SceneObject>) => void;
  onApplyCustomPreset: (objectId: string, preset: CustomMaterialPreset) => void;
  onExportRtmat: (objectId: string) => void;
  onImportRtmat: (file: File) => Promise<boolean>;
  onDeleteCustomPreset: (presetId: string) => void;
  rtmatBusy?: boolean;
  rtmatFeedback?: RtmatFeedback | null;
  onDismissFeedback?: () => void;
  showHeader?: boolean;
}

function isPresetActive(obj: SceneObject | null, preset: MaterialPreset): boolean {
  if (!obj) return false;
  const eff = resolveEffectiveMaterial(obj);
  const p = preset.patch;
  const sameAlbedo =
    p.albedo === undefined || obj.albedo.toLowerCase() === p.albedo.toLowerCase();
  const sameRoughness =
    p.roughness === undefined || Math.abs(obj.roughness - p.roughness) < 0.02;
  const sameMetallic = Math.abs(eff.metallic - (p.metallic ?? 0)) < 0.02;
  const sameTransmissive = Boolean(eff.transmissive) === Boolean(p.transmissive);
  const sameSSS = Math.abs(eff.subsurface - (p.subsurface ?? 0)) < 0.02;
  const sameIrid = Math.abs(eff.iridescence - (p.iridescence ?? 0)) < 0.02;
  const sameSheen = Math.abs(eff.sheen - (p.sheen ?? 0)) < 0.02;
  const sameAniso = Math.abs(eff.anisotropy - (p.anisotropy ?? 0)) < 0.02;
  const sameTranslucency = Math.abs(eff.translucency - (p.translucency ?? 0)) < 0.02;
  const sameRetro = Math.abs(eff.retroreflection - (p.retroreflection ?? 0)) < 0.02;
  const sameFlake = Math.abs(eff.flakeAmount - (p.flakeAmount ?? 0)) < 0.02;
  const sameEmit = Math.abs(eff.emissionIntensity - (p.emissionIntensity ?? 0)) < 0.1;
  const sameProc = eff.proceduralTexType === (p.proceduralTexType ?? 'none');

  return (
    sameAlbedo &&
    sameRoughness &&
    sameMetallic &&
    sameTransmissive &&
    sameSSS &&
    sameIrid &&
    sameSheen &&
    sameAniso &&
    sameTranslucency &&
    sameRetro &&
    sameFlake &&
    sameEmit &&
    sameProc
  );
}

export const MaterialPresetLibrary: React.FC<MaterialPresetLibraryProps> = ({
  selectedObject,
  customPresets,
  onApplyPreset,
  onApplyCustomPreset,
  onExportRtmat,
  onImportRtmat,
  onDeleteCustomPreset,
  rtmatBusy = false,
  rtmatFeedback = null,
  onDismissFeedback,
  showHeader = true,
}) => {
  const [filter, setFilter] = useState<FilterTab>('All');
  const [isDragOver, setIsDragOver] = useState(false);
  const rtmatInputRef = useRef<HTMLInputElement>(null);

  const filteredPresets = useMemo<(MaterialPreset | CustomMaterialPreset)[]>(() => {
    if (filter === 'Custom') return customPresets;
    if (filter === 'All') return [...customPresets, ...MATERIAL_PRESETS];
    return MATERIAL_PRESETS.filter((p) => p.category === filter);
  }, [filter, customPresets]);

  const handleImportFile = async (file: File) => {
    const ok = await onImportRtmat(file);
    if (ok) {
      setFilter('Custom');
    }
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      await handleImportFile(file);
    }
  };

  return (
    <div
      className={`space-y-2.5 rounded-md transition-colors ${
        isDragOver ? 'ring-1 ring-amber-500/70 bg-amber-500/5 p-1 -m-1' : ''
      }`}
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragOver(true);
      }}
      onDragLeave={() => setIsDragOver(false)}
      onDrop={handleDrop}
    >
      {showHeader && (
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold text-zinc-300 flex items-center gap-1.5 whitespace-nowrap shrink-0">
            <Palette className="w-3.5 h-3.5 text-amber-500" />
            Material Presets
          </span>
          <span
            className="text-[11px] text-zinc-400 truncate max-w-[130px]"
            title={selectedObject ? `Target: ${selectedObject.name}` : 'No object selected'}
          >
            {selectedObject ? selectedObject.name : 'No selection'}
          </span>
        </div>
      )}

      {/* .RTMAT File Import / Export Controls */}
      <div className="grid grid-cols-2 gap-1.5">
        <input
          ref={rtmatInputRef}
          type="file"
          accept=".rtmat,.RTMAT"
          onChange={async (e) => {
            const file = e.target.files?.[0];
            if (file) {
              await handleImportFile(file);
            }
            e.target.value = '';
          }}
          className="hidden"
        />
        <button
          type="button"
          disabled={rtmatBusy}
          onClick={() => rtmatInputRef.current?.click()}
          title="Import a .RTMAT material file into the Custom category"
          className="flex items-center justify-center gap-1.5 py-1.5 px-2 rounded bg-zinc-900 hover:bg-zinc-800 disabled:opacity-50 border border-zinc-800 hover:border-zinc-700 text-[11px] font-medium text-zinc-200 transition-colors whitespace-nowrap"
        >
          <FileUp className="w-3.5 h-3.5 text-amber-400 shrink-0" />
          Import .RTMAT
        </button>
        <button
          type="button"
          disabled={!selectedObject || rtmatBusy}
          onClick={() => selectedObject && onExportRtmat(selectedObject.id)}
          title={
            selectedObject
              ? `Export "${selectedObject.name}" material as .RTMAT`
              : 'Select an object to export its material as .RTMAT'
          }
          className="flex items-center justify-center gap-1.5 py-1.5 px-2 rounded bg-zinc-900 hover:bg-zinc-800 disabled:opacity-45 disabled:cursor-not-allowed border border-zinc-800 hover:border-zinc-700 text-[11px] font-medium text-zinc-200 transition-colors whitespace-nowrap"
        >
          <Download className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
          Export .RTMAT
        </button>
      </div>

      {/* Inline Status / Validation Banner */}
      {rtmatFeedback && (
        <div
          role="status"
          className={`flex items-start justify-between gap-2 px-2 py-1.5 rounded border text-[11px] leading-snug ${
            rtmatFeedback.kind === 'error'
              ? 'bg-red-500/10 border-red-500/40 text-red-200'
              : 'bg-emerald-500/10 border-emerald-500/40 text-emerald-200'
          }`}
        >
          <span className="min-w-0 break-words">{rtmatFeedback.message}</span>
          {onDismissFeedback && (
            <button
              type="button"
              onClick={onDismissFeedback}
              aria-label="Dismiss message"
              className="p-0.5 opacity-70 hover:opacity-100 shrink-0"
            >
              <X className="w-3 h-3" />
            </button>
          )}
        </div>
      )}

      {/* Coherent Category Tabs */}
      <div className="space-y-1 p-1 bg-zinc-900 border border-zinc-800 rounded-md">
        <div className="grid grid-cols-2 gap-1">
          {PRIMARY_TABS.map((tab) => {
            const active = filter === tab.id;
            const label =
              tab.id === 'Custom' ? `Custom (${customPresets.length})` : tab.label;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilter(tab.id)}
                className={`py-1 px-1.5 text-[10px] font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-amber-500/20 text-amber-200 border border-amber-500/40'
                    : 'text-zinc-400 hover:text-zinc-200 border border-transparent'
                }`}
              >
                {label}
              </button>
            );
          })}
        </div>
        <div className="grid grid-cols-4 gap-1">
          {BUILTIN_TABS.map((tab) => {
            const active = filter === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilter(tab.id)}
                className={`py-1 px-1 text-[10px] font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-amber-500/20 text-amber-200 border border-amber-500/40'
                    : 'text-zinc-400 hover:text-zinc-200 border border-transparent'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Swatch Grid */}
      {filter === 'Custom' && filteredPresets.length === 0 ? (
        <div className="py-4 px-2.5 rounded border border-dashed border-zinc-800 bg-zinc-900/40 text-[11px] text-zinc-400 text-center space-y-1">
          <p className="text-zinc-300 font-medium">No custom .RTMAT materials yet</p>
          <p className="text-[10px] text-zinc-500">
            Import or drop a .RTMAT file above, or export a selected object&apos;s material.
          </p>
        </div>
      ) : (
        <div className="space-y-1.5">
          {!selectedObject && (
            <div className="py-1.5 px-2 rounded border border-zinc-800/80 bg-zinc-900/40 text-[10px] text-zinc-400 text-center">
              Select an object in the viewport or scene list to apply a preset.
            </div>
          )}
          <div className="grid grid-cols-3 gap-1.5 max-h-60 overflow-y-auto pr-0.5">
            {filteredPresets.map((preset) => {
              const isCustom = preset.category === 'Custom';
              const customPreset = isCustom ? (preset as CustomMaterialPreset) : null;
              const texCount = customPreset ? Object.keys(customPreset.textures).length : 0;
              const active = isPresetActive(selectedObject, preset);

              return (
                <div key={preset.id} className="relative group">
                  <button
                    type="button"
                    disabled={!selectedObject}
                    onClick={() => {
                      if (!selectedObject) return;
                      if (customPreset) {
                        onApplyCustomPreset(selectedObject.id, customPreset);
                      } else {
                        onApplyPreset(selectedObject.id, preset.patch);
                      }
                    }}
                    title={
                      customPreset
                        ? `${preset.name} · Custom${texCount > 0 ? ` (${texCount} embedded map${texCount > 1 ? 's' : ''})` : ''}`
                        : `${preset.name} · ${preset.category}`
                    }
                    className={`w-full flex flex-col items-center gap-1 p-1.5 rounded border transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-amber-500 disabled:opacity-60 disabled:cursor-not-allowed ${
                      active
                        ? 'bg-amber-500/15 border-amber-500/50 text-amber-100'
                        : 'bg-zinc-900/70 hover:bg-zinc-800 border-zinc-800 hover:border-zinc-700 text-zinc-300'
                    }`}
                  >
                    <div className="relative">
                      <span
                        className="block w-6 h-6 rounded-full border border-white/20 shadow-inner shrink-0"
                        style={{ background: preset.swatch }}
                      />
                      {texCount > 0 && (
                        <span
                          title={`${texCount} embedded 1024×1024 PNG map${texCount > 1 ? 's' : ''}`}
                          className="absolute -bottom-0.5 -right-1 w-3.5 h-3.5 rounded-full bg-zinc-950 border border-cyan-500/60 flex items-center justify-center"
                        >
                          <ImageIcon className="w-2 h-2 text-cyan-400" />
                        </span>
                      )}
                    </div>
                    <span className="text-[10px] font-medium truncate w-full text-center">
                      {preset.name}
                    </span>
                  </button>
                  {customPreset && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteCustomPreset(customPreset.id);
                      }}
                      title={`Delete ${customPreset.name}`}
                      aria-label={`Delete ${customPreset.name}`}
                      className="absolute top-1 right-1 p-0.5 rounded bg-zinc-950/85 text-zinc-500 hover:text-red-400 opacity-0 group-hover:opacity-100 focus-visible:opacity-100 transition-opacity"
                    >
                      <Trash2 className="w-2.5 h-2.5" />
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
