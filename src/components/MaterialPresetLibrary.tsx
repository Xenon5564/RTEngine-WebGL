import React, { useMemo, useState } from 'react';
import { Palette } from 'lucide-react';
import { MATERIAL_PRESETS, MaterialCategory, MaterialPreset } from '../engine/materialPresets';
import { resolveEffectiveMaterial } from '../engine/materialUtils';
import { SceneObject } from '../engine/types';

type FilterTab = 'All' | MaterialCategory;

const FILTER_TABS: { id: FilterTab; label: string }[] = [
  { id: 'All', label: 'All' },
  { id: 'Metal', label: 'Metals' },
  { id: 'Plastic', label: 'Plastics' },
  { id: 'Glass', label: 'Glass' },
  { id: 'Stone', label: 'Stone' },
  { id: 'SSS', label: 'SSS' },
  { id: 'Natural', label: 'Natural' },
  { id: 'ClothFX', label: 'Cloth/FX' },
  { id: 'Light', label: 'Lights' },
];

interface MaterialPresetLibraryProps {
  selectedObject: SceneObject | null;
  onApplyPreset: (objectId: string, patch: Partial<SceneObject>) => void;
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
  onApplyPreset,
  showHeader = true,
}) => {
  const [filter, setFilter] = useState<FilterTab>('All');

  const filteredPresets = useMemo(() => {
    if (filter === 'All') return MATERIAL_PRESETS;
    return MATERIAL_PRESETS.filter((p) => p.category === filter);
  }, [filter]);

  return (
    <div className="space-y-2.5">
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

      {/* Coherent Category Tabs */}
      <div className="grid grid-cols-3 gap-1 p-1 bg-zinc-900 border border-zinc-800 rounded-md">
        {FILTER_TABS.map((tab) => {
          const active = filter === tab.id;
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
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Swatch Grid */}
      {!selectedObject ? (
        <div className="py-3 px-2.5 rounded border border-zinc-800/80 bg-zinc-900/40 text-[11px] text-zinc-400 text-center">
          Click an object in the viewport or scene list to apply a material preset.
        </div>
      ) : (
        <div className="grid grid-cols-3 gap-1.5 max-h-60 overflow-y-auto pr-0.5">
          {filteredPresets.map((preset) => {
            const active = isPresetActive(selectedObject, preset);
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => onApplyPreset(selectedObject.id, preset.patch)}
                title={`${preset.name} · ${preset.category}`}
                className={`flex flex-col items-center gap-1 p-1.5 rounded border transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-amber-500 ${
                  active
                    ? 'bg-amber-500/15 border-amber-500/50 text-amber-100'
                    : 'bg-zinc-900/70 hover:bg-zinc-800 border-zinc-800 hover:border-zinc-700 text-zinc-300'
                }`}
              >
                <span
                  className="w-6 h-6 rounded-full border border-white/20 shadow-inner shrink-0"
                  style={{ background: preset.swatch }}
                />
                <span className="text-[10px] font-medium truncate w-full text-center">
                  {preset.name}
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
};
