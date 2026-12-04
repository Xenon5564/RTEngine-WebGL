import React, { useRef, useState } from 'react';
import {
  BookmarkPlus,
  Box,
  Circle,
  Copy,
  Cylinder,
  Download,
  Eye,
  EyeOff,
  FilePlus2,
  FileUp,
  FolderOpen,
  ImagePlus,
  Layers,
  Move3d,
  Palette,
  Plus,
  Sparkles,
  Square,
  Sun,
  Torus,
  Trash2,
  Triangle,
  X,
} from 'lucide-react';
import {
  BuiltinMeshType,
  MeshData,
  ProceduralTexType,
  SceneObject,
  TextureChannel,
  UploadedTextureEntry,
} from '../engine/types';
import {
  buildFeatureTogglePatch,
  isMaterialFeatureEnabled,
  MaterialFeatureKey,
} from '../engine/materialUtils';
import { SCENE_PRESETS, ScenePreset } from '../engine/scenes';
import { parseOBJ } from '../engine/objLoader';
import {
  CollapsibleSection,
  FeatureSwitchCard,
  TooltipSlider,
} from './InspectorPrimitives';
import { MaterialPresetLibrary, RtmatFeedback } from './MaterialPresetLibrary';
import { CustomMaterialPreset } from '../engine/customPresetStore';

interface SceneInspectorPanelProps {
  activeSceneId: string;
  savedSnapshots: ScenePreset[];
  uploadedTextures: Record<TextureChannel, UploadedTextureEntry[]>;
  customPresets: CustomMaterialPreset[];
  onSelectScene: (sceneId: string) => void;
  onCreateEmptyScene: () => void;
  onSaveSnapshot: (name: string) => void;
  onDeleteSnapshot: (id: string) => void;
  onExportScene: () => void;
  onImportScene: (file: File) => void;
  objects: SceneObject[];
  selectedObjectId: string | null;
  onSelectObject: (id: string | null) => void;
  onUpdateMaterial: (id: string, patch: Partial<SceneObject>) => void;
  onUpdateTransform: (id: string, patch: Partial<SceneObject>) => void;
  onApplyMaterialPreset: (id: string, patch: Partial<SceneObject>) => void;
  onApplyCustomPreset: (id: string, preset: CustomMaterialPreset) => void;
  onExportRtmat: (id: string) => void;
  onImportRtmat: (file: File) => Promise<boolean>;
  onDeleteCustomPreset: (presetId: string) => void;
  rtmatBusy?: boolean;
  rtmatFeedback?: RtmatFeedback | null;
  onDismissRtmatFeedback?: () => void;
  onUploadSurfaceTexture: (objectId: string, channel: TextureChannel, file: File) => void;
  onGenerateFlakeNormalMap: (objectId: string) => Promise<{
    layerId: number;
    previewUrl: string;
    pngBytes: Uint8Array;
    filename: string;
  } | null>;
  onAddObject: (meshType: BuiltinMeshType, customMesh?: MeshData) => void;
  onDuplicateObject: (id: string) => void;
  onDeleteObject: (id: string) => void;
}

function Vec3Field({
  label,
  value,
  step = 0.1,
  onChange,
}: {
  label: string;
  value: [number, number, number];
  step?: number;
  onChange: (next: [number, number, number]) => void;
}) {
  const axes: ('X' | 'Y' | 'Z')[] = ['X', 'Y', 'Z'];
  return (
    <div className="space-y-1">
      <span className="text-[11px] text-zinc-400 block">{label}</span>
      <div className="grid grid-cols-3 gap-1.5">
        {axes.map((axis, idx) => (
          <label
            key={axis}
            className="flex items-center bg-zinc-900 border border-zinc-800 rounded px-1.5 py-1 text-[11px] focus-within:border-amber-500/70"
          >
            <span className="text-zinc-500 mr-1 font-mono">{axis}</span>
            <input
              type="number"
              step={step}
              value={Number(value[idx].toFixed(3))}
              onChange={(e) => {
                const parsed = parseFloat(e.target.value);
                if (Number.isNaN(parsed)) return;
                const copy: [number, number, number] = [...value] as [number, number, number];
                copy[idx] = parsed;
                onChange(copy);
              }}
              className="w-full bg-transparent text-zinc-200 font-mono tabular-nums focus:outline-none text-right"
            />
          </label>
        ))}
      </div>
    </div>
  );
}

function SurfaceMapSlot({
  label,
  channel,
  activeId,
  entries,
  onSelect,
  onUpload,
}: {
  label: string;
  channel: TextureChannel;
  activeId: number;
  entries: UploadedTextureEntry[];
  onSelect: (id: number) => void;
  onUpload: (channel: TextureChannel, file: File) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const activeEntry = entries.find((entry) => entry.id === activeId) ?? null;

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-zinc-400">{label}</span>
        {activeId >= 0 && (
          <button
            type="button"
            onClick={() => onSelect(-1)}
            title={`Clear ${label}`}
            className="text-[10px] text-zinc-500 hover:text-red-400 flex items-center gap-0.5 whitespace-nowrap shrink-0"
          >
            <X className="w-2.5 h-2.5" />
            Clear
          </button>
        )}
      </div>
      <div className="flex items-center gap-1.5">
        <div className="w-6 h-6 rounded bg-zinc-900 border border-zinc-800 overflow-hidden shrink-0 flex items-center justify-center">
          {activeEntry?.previewUrl ? (
            <img
              src={activeEntry.previewUrl}
              alt={activeEntry.name}
              className="w-full h-full object-cover"
            />
          ) : (
            <span className="text-[9px] font-mono text-zinc-600">—</span>
          )}
        </div>
        <select
          value={activeId}
          aria-label={label}
          onChange={(e) => onSelect(parseInt(e.target.value, 10))}
          className="flex-1 min-w-0 bg-zinc-900 border border-zinc-800 rounded px-1.5 py-1 text-[11px] text-zinc-200 focus:outline-none focus:border-amber-500"
        >
          <option value={-1}>None</option>
          {entries.map((entry) => (
            <option key={entry.id} value={entry.id}>
              {entry.name}
            </option>
          ))}
        </select>
        <input
          ref={inputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp,image/*"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) onUpload(channel, file);
            e.target.value = '';
          }}
          className="hidden"
        />
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          title={`Upload ${label}`}
          aria-label={`Upload ${label}`}
          className="p-1.5 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300 shrink-0"
        >
          <ImagePlus className="w-3.5 h-3.5 text-amber-400" />
        </button>
      </div>
    </div>
  );
}

export const SceneInspectorPanel: React.FC<SceneInspectorPanelProps> = ({
  activeSceneId,
  savedSnapshots,
  uploadedTextures,
  customPresets,
  onSelectScene,
  onCreateEmptyScene,
  onSaveSnapshot,
  onDeleteSnapshot,
  onExportScene,
  onImportScene,
  objects,
  selectedObjectId,
  onSelectObject,
  onUpdateMaterial,
  onUpdateTransform,
  onApplyMaterialPreset,
  onApplyCustomPreset,
  onExportRtmat,
  onImportRtmat,
  onDeleteCustomPreset,
  rtmatBusy,
  rtmatFeedback,
  onDismissRtmatFeedback,
  onUploadSurfaceTexture,
  onGenerateFlakeNormalMap,
  onAddObject,
  onDuplicateObject,
  onDeleteObject,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const jsonInputRef = useRef<HTMLInputElement>(null);
  const [showSaveInput, setShowSaveInput] = useState(false);
  const [snapshotName, setSnapshotName] = useState('');
  const [generatingFlakeNormal, setGeneratingFlakeNormal] = useState(false);
  const [flakeNormalMapPreview, setFlakeNormalMapPreview] = useState<{
    objectId: string;
    layerId: number;
    previewUrl: string;
    pngBytes: Uint8Array;
    filename: string;
  } | null>(null);
  const selected = objects.find((o) => o.id === selectedObjectId) ?? null;

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const mesh = parseOBJ(text, file.name.replace(/\.obj$/i, ''), true);
    if (mesh.indices.length > 0) {
      onAddObject('custom', mesh);
    }
    e.target.value = '';
  };

  const handleJsonImportChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    onImportScene(file);
    e.target.value = '';
  };

  const handleOpenSaveInput = () => {
    const baseName =
      SCENE_PRESETS.find((p) => p.id === activeSceneId)?.name ??
      savedSnapshots.find((s) => s.id === activeSceneId)?.name ??
      'Custom Scene';
    setSnapshotName(`${baseName} ${savedSnapshots.length + 1}`);
    setShowSaveInput((v) => !v);
  };

  const handleCommitSnapshot = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = snapshotName.trim();
    if (!trimmed) return;
    onSaveSnapshot(trimmed);
    setShowSaveInput(false);
  };

  const toggleFeature = (obj: SceneObject, key: MaterialFeatureKey, enabled: boolean) => {
    onUpdateMaterial(obj.id, buildFeatureTogglePatch(obj, key, enabled));
  };

  const featMetallic = selected ? isMaterialFeatureEnabled(selected, 'metallic') : false;
  const featClearcoat = selected ? isMaterialFeatureEnabled(selected, 'clearcoat') : false;
  const featTransmission = selected ? isMaterialFeatureEnabled(selected, 'transmission') : false;
  const featSSS = selected ? isMaterialFeatureEnabled(selected, 'subsurface') : false;
  const featIridescence = selected ? isMaterialFeatureEnabled(selected, 'iridescence') : false;
  const featSheen = selected ? isMaterialFeatureEnabled(selected, 'sheen') : false;
  const featAnisotropy = selected ? isMaterialFeatureEnabled(selected, 'anisotropy') : false;
  const featFlakes = selected ? isMaterialFeatureEnabled(selected, 'flakes') : false;
  const featTranslucency = selected ? isMaterialFeatureEnabled(selected, 'translucency') : false;
  const featRetro = selected ? isMaterialFeatureEnabled(selected, 'retroreflection') : false;
  const featEmission = selected ? isMaterialFeatureEnabled(selected, 'emission') : false;
  const featProcedural = selected ? isMaterialFeatureEnabled(selected, 'procedural') : false;
  const featSurfaceMaps = selected ? isMaterialFeatureEnabled(selected, 'surfaceMaps') : false;

  return (
    <aside className="w-80 shrink-0 bg-zinc-950 border-r border-zinc-800/80 flex flex-col h-full overflow-hidden">
      {/* Scene Presets + Save / Load JSON */}
      <div className="p-3 border-b border-zinc-800/80 space-y-2 max-h-56 overflow-y-auto">
        <div className="flex items-center justify-between gap-1">
          <span className="text-xs font-semibold text-zinc-300 flex items-center gap-1.5 whitespace-nowrap">
            <Layers className="w-3.5 h-3.5 text-amber-500" />
            Scene Presets ({SCENE_PRESETS.length})
          </span>
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={onCreateEmptyScene}
              title="Create Empty Scene"
              aria-label="Create Empty Scene"
              className={`px-1.5 py-0.5 rounded border flex items-center gap-1 text-[10px] whitespace-nowrap shrink-0 transition-colors ${
                activeSceneId === 'empty-scene'
                  ? 'bg-amber-500/20 border-amber-500/50 text-amber-200'
                  : 'bg-zinc-900 hover:bg-zinc-800 border-zinc-800 text-zinc-300'
              }`}
            >
              <FilePlus2 className="w-3 h-3 text-amber-400" />
              Empty
            </button>
            <button
              type="button"
              onClick={handleOpenSaveInput}
              title="Save Scene Snapshot"
              className="px-1.5 py-0.5 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300 flex items-center gap-1 text-[10px] whitespace-nowrap shrink-0"
            >
              <BookmarkPlus className="w-3 h-3 text-amber-400" />
              Save
            </button>
            <button
              type="button"
              onClick={onExportScene}
              title="Export Scene JSON"
              aria-label="Export Scene JSON"
              className="p-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300 shrink-0"
            >
              <Download className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={() => jsonInputRef.current?.click()}
              title="Import Scene JSON"
              aria-label="Import Scene JSON"
              className="p-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300 shrink-0"
            >
              <FolderOpen className="w-3 h-3" />
            </button>
            <input
              ref={jsonInputRef}
              type="file"
              accept=".json,application/json"
              onChange={handleJsonImportChange}
              className="hidden"
            />
          </div>
        </div>

        {showSaveInput && (
          <form onSubmit={handleCommitSnapshot} className="flex items-center gap-1">
            <input
              type="text"
              value={snapshotName}
              onChange={(e) => setSnapshotName(e.target.value)}
              placeholder="Snapshot name..."
              className="flex-1 min-w-0 bg-zinc-900 border border-zinc-700 rounded px-2 py-1 text-[11px] text-zinc-100 focus:outline-none focus:border-amber-500"
              autoFocus
            />
            <button
              type="submit"
              className="px-2 py-1 rounded text-[11px] font-medium bg-amber-500/20 border border-amber-500/50 text-amber-200 hover:bg-amber-500/30 whitespace-nowrap shrink-0"
            >
              Store
            </button>
          </form>
        )}

        <div className="grid grid-cols-1 gap-1.5">
          {SCENE_PRESETS.map((preset) => {
            const active = preset.id === activeSceneId;
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => onSelectScene(preset.id)}
                className={`text-left px-2.5 py-1.5 rounded border transition-colors ${
                  active
                    ? 'bg-amber-500/15 border-amber-500/50 text-amber-200'
                    : 'bg-zinc-900/70 border-zinc-800/80 text-zinc-300 hover:bg-zinc-900 hover:border-zinc-700'
                }`}
              >
                <div className="text-xs font-medium truncate">{preset.name}</div>
                <div className="text-[11px] text-zinc-400 truncate">{preset.subtitle}</div>
              </button>
            );
          })}

          {savedSnapshots.length > 0 && (
            <div className="pt-1 border-t border-zinc-800/70 space-y-1">
              <div className="text-[10px] font-semibold text-zinc-500">Saved Snapshots</div>
              {savedSnapshots.map((snap) => {
                const active = snap.id === activeSceneId;
                return (
                  <div
                    key={snap.id}
                    className={`flex items-center justify-between px-2.5 py-1.5 rounded border transition-colors ${
                      active
                        ? 'bg-amber-500/15 border-amber-500/50 text-amber-200'
                        : 'bg-zinc-900/70 border-zinc-800/80 text-zinc-300 hover:bg-zinc-900 hover:border-zinc-700'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => onSelectScene(snap.id)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="text-xs font-medium truncate">{snap.name}</div>
                      <div className="text-[10px] text-zinc-400 truncate">{snap.subtitle}</div>
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteSnapshot(snap.id)}
                      title={`Delete ${snap.name}`}
                      aria-label={`Delete ${snap.name}`}
                      className="p-1 text-zinc-500 hover:text-red-400 shrink-0"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Hierarchy + Add */}
      <div className="p-3 border-b border-zinc-800/80 flex flex-col max-h-44">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-zinc-300">
            Scene Objects ({objects.length})
          </span>
          <div className="flex items-center gap-1 flex-wrap justify-end">
            <button
              type="button"
              title="Add Box (Procedural)"
              aria-label="Add Box"
              onClick={() => onAddObject('box')}
              className="p-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300"
            >
              <Box className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              title="Add Sphere (Procedural)"
              aria-label="Add Sphere"
              onClick={() => onAddObject('sphere')}
              className="p-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300"
            >
              <Circle className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              title="Add Cylinder (Procedural)"
              aria-label="Add Cylinder"
              onClick={() => onAddObject('cylinder')}
              className="p-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300"
            >
              <Cylinder className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              title="Add Toroid (Procedural)"
              aria-label="Add Toroid"
              onClick={() => onAddObject('toroid')}
              className="p-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300"
            >
              <Torus className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              title="Add Plane (Procedural)"
              aria-label="Add Plane"
              onClick={() => onAddObject('plane')}
              className="p-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300"
            >
              <Square className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              title="Add Prism"
              aria-label="Add Prism"
              onClick={() => onAddObject('prism')}
              className="p-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300"
            >
              <Triangle className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              title="Import .OBJ Mesh"
              onClick={() => fileInputRef.current?.click()}
              className="px-1.5 py-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300 flex items-center gap-1 text-[11px] whitespace-nowrap shrink-0"
            >
              <FileUp className="w-3 h-3" />
              OBJ
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".obj"
              onChange={handleFileChange}
              className="hidden"
            />
          </div>
        </div>

        <div className="overflow-y-auto space-y-1 pr-1">
          {objects.length === 0 ? (
            <div className="py-3 text-center text-[11px] text-zinc-500">
              Empty scene. Add a shape above or import an .OBJ.
            </div>
          ) : (
            objects.map((obj) => {
              const isSelected = obj.id === selectedObjectId;
              const emits = isMaterialFeatureEnabled(obj, 'emission') && obj.emissionIntensity > 0;
              const specialOptical =
                obj.transmissive ||
                (isMaterialFeatureEnabled(obj, 'iridescence') && obj.iridescence > 0.1) ||
                (isMaterialFeatureEnabled(obj, 'subsurface') && obj.subsurface > 0.1);
              return (
                <div
                  key={obj.id}
                  className={`flex items-center justify-between px-2 py-1 rounded text-xs border ${
                    isSelected
                      ? 'bg-amber-500/15 border-amber-500/50 text-zinc-100'
                      : 'bg-zinc-900/40 border-transparent hover:bg-zinc-900 text-zinc-300'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelectObject(obj.id)}
                    className="flex items-center gap-1.5 min-w-0 flex-1 text-left"
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-sm shrink-0 border border-white/20"
                      style={{
                        backgroundColor: emits ? obj.emissionColor : obj.albedo,
                      }}
                    />
                    <span className="truncate">{obj.name}</span>
                  </button>
                  <div className="flex items-center gap-1 shrink-0 ml-1">
                    {emits && <Sun className="w-3 h-3 text-amber-400" />}
                    {specialOptical && <Sparkles className="w-3 h-3 text-cyan-400" />}
                    <button
                      type="button"
                      onClick={() => onDuplicateObject(obj.id)}
                      className="p-0.5 text-zinc-500 hover:text-amber-300"
                      title={`Duplicate ${obj.name}`}
                      aria-label={`Duplicate ${obj.name}`}
                    >
                      <Copy className="w-3 h-3" />
                    </button>
                    <button
                      type="button"
                      onClick={() => onUpdateTransform(obj.id, { visible: !obj.visible })}
                      className="p-0.5 text-zinc-500 hover:text-zinc-200"
                      title={obj.visible ? `Hide ${obj.name}` : `Show ${obj.name}`}
                      aria-label={obj.visible ? `Hide ${obj.name}` : `Show ${obj.name}`}
                    >
                      {obj.visible ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteObject(obj.id)}
                      className="p-0.5 text-zinc-500 hover:text-red-400"
                      title={`Delete ${obj.name}`}
                      aria-label={`Delete ${obj.name}`}
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Selected Object Inspector & Material Presets */}
      <div className="flex-1 overflow-y-auto p-3 space-y-3.5">
        {/* 1. Material Preset Library (Always available for Custom .RTMAT import/browse) */}
        <CollapsibleSection
          title="Material Presets"
          icon={<Palette className="w-3.5 h-3.5 text-amber-500 shrink-0" />}
          defaultOpen={true}
        >
          <MaterialPresetLibrary
            selectedObject={selected}
            customPresets={customPresets}
            onApplyPreset={onApplyMaterialPreset}
            onApplyCustomPreset={onApplyCustomPreset}
            onExportRtmat={onExportRtmat}
            onImportRtmat={onImportRtmat}
            onDeleteCustomPreset={onDeleteCustomPreset}
            rtmatBusy={rtmatBusy}
            rtmatFeedback={rtmatFeedback}
            onDismissFeedback={onDismissRtmatFeedback}
            showHeader={false}
          />
        </CollapsibleSection>

        {!selected ? (
          <div className="text-center py-6 text-xs text-zinc-500 space-y-1 border-t border-zinc-800/70">
            <Plus className="w-5 h-5 mx-auto text-zinc-600" />
            <p>Click an object in the viewport or list to inspect its material and transform.</p>
          </div>
        ) : (
          <>
            {/* Object Header */}
            <div className="flex items-center justify-between border-y border-zinc-800 py-2">
              <input
                type="text"
                aria-label="Object Name"
                value={selected.name}
                onChange={(e) => onUpdateMaterial(selected.id, { name: e.target.value })}
                className="bg-transparent text-xs font-semibold text-zinc-100 focus:outline-none border-b border-transparent focus:border-amber-500 w-full"
              />
              <span className="text-[11px] font-mono text-zinc-500 ml-2 shrink-0">
                {selected.meshType}
              </span>
            </div>

            {/* 2. Transform & Geometry */}
            <CollapsibleSection
              title="Transform & Geometry"
              icon={<Move3d className="w-3.5 h-3.5 text-amber-500 shrink-0" />}
              defaultOpen={true}
              className="pt-2.5 border-t border-zinc-800/70"
            >
              <Vec3Field
                label="Position"
                value={selected.position}
                step={0.1}
                onChange={(position) => onUpdateTransform(selected.id, { position })}
              />
              <Vec3Field
                label="Rotation (°)"
                value={selected.rotation}
                step={5}
                onChange={(rotation) => onUpdateTransform(selected.id, { rotation })}
              />
              <Vec3Field
                label="Scale"
                value={selected.scale}
                step={0.1}
                onChange={(scale) => onUpdateTransform(selected.id, { scale })}
              />
              {selected.meshType === 'toroid' && (
                <div className="pt-1.5 space-y-2 border-t border-zinc-800/50">
                  <TooltipSlider
                    label="Tube Radius"
                    tooltip="Thickness of the procedural toroid ring relative to its outer diameter."
                    value={selected.toroidTubeRatio ?? 0.15}
                    min={0.05}
                    max={0.45}
                    step={0.01}
                    onChange={(toroidTubeRatio) =>
                      onUpdateTransform(selected.id, { toroidTubeRatio })
                    }
                  />
                </div>
              )}
              {(selected.meshType === 'prism' || selected.meshType === 'custom') && (
                <div className="pt-1.5 space-y-2 border-t border-zinc-800/50">
                  <label className="flex items-center justify-between text-[11px] cursor-pointer">
                    <span className="text-zinc-300 font-medium">Smooth Normals</span>
                    <input
                      type="checkbox"
                      checked={selected.smoothNormals}
                      onChange={(e) =>
                        onUpdateTransform(selected.id, { smoothNormals: e.target.checked })
                      }
                      className="accent-amber-500 rounded"
                    />
                  </label>
                  {selected.smoothNormals && (
                    <TooltipSlider
                      label="Crease Angle"
                      tooltip="Maximum angle between adjacent polygon faces that still blends vertex normals smoothly."
                      value={selected.smoothAngle}
                      min={0}
                      max={180}
                      step={1}
                      suffix="°"
                      onChange={(smoothAngle) =>
                        onUpdateTransform(selected.id, { smoothAngle })
                      }
                    />
                  )}
                </div>
              )}
            </CollapsibleSection>

            {/* 3. Base Surface (Always Active PBR Core) */}
            <div className="space-y-2.5 pt-2.5 border-t border-zinc-800/70">
              <div className="text-xs font-semibold text-zinc-300">Base Surface (PBR)</div>
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-zinc-400">Albedo Color</span>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-zinc-400">{selected.albedo}</span>
                  <input
                    type="color"
                    aria-label="Albedo Color"
                    value={selected.albedo}
                    onChange={(e) => onUpdateMaterial(selected.id, { albedo: e.target.value })}
                    className="w-7 h-5 rounded cursor-pointer bg-transparent border border-zinc-700"
                  />
                </div>
              </div>
              <TooltipSlider
                label="Roughness"
                tooltip="Controls microfacet surface scatter: 0 is mirror-sharp, 1 is soft matte diffuse."
                value={selected.roughness}
                min={0}
                max={1}
                step={0.01}
                onChange={(roughness) => onUpdateMaterial(selected.id, { roughness })}
              />
              <TooltipSlider
                label="Index of Refraction (IOR)"
                tooltip="Sets dielectric Fresnel reflection strength and refraction bending angle for glass or water."
                value={selected.IOR}
                min={1.0}
                max={2.6}
                step={0.01}
                onChange={(IOR) => onUpdateMaterial(selected.id, { IOR })}
              />
            </div>

            {/* 4. Modular Material Properties (Boolean Switches) */}
            <div className="space-y-2 pt-2.5 border-t border-zinc-800/70">
              <div className="text-xs font-semibold text-zinc-300">
                Material Properties
              </div>

              <FeatureSwitchCard
                title="Metallic"
                subtitle="Conductive colored specular reflection"
                enabled={featMetallic}
                onToggle={(enabled) => toggleFeature(selected, 'metallic', enabled)}
              >
                <TooltipSlider
                  label="Metallic Weight"
                  tooltip="Blends between dielectric diffuse/specular (0) and tinted conductive metal reflection (1)."
                  value={selected.metallic}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={(metallic) => onUpdateMaterial(selected.id, { metallic })}
                />
              </FeatureSwitchCard>

              <FeatureSwitchCard
                title="Clearcoat Layer"
                subtitle="Glossy dielectric lacquer topcoat"
                enabled={featClearcoat}
                onToggle={(enabled) => toggleFeature(selected, 'clearcoat', enabled)}
              >
                <TooltipSlider
                  label="Clearcoat"
                  tooltip="Adds a clear secondary dielectric specular varnish layer over paint, wood, or carbon."
                  value={selected.clearcoat}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={(clearcoat) => onUpdateMaterial(selected.id, { clearcoat })}
                />
                <TooltipSlider
                  label="Coat Roughness"
                  tooltip="Microfacet blur of the clearcoat top layer independently of the underlying surface."
                  value={selected.coatRoughness}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={(coatRoughness) => onUpdateMaterial(selected.id, { coatRoughness })}
                />
              </FeatureSwitchCard>

              <FeatureSwitchCard
                title="Transmission (Glass & Water)"
                subtitle="Refraction, caustics & dispersion"
                enabled={featTransmission}
                onToggle={(enabled) => toggleFeature(selected, 'transmission', enabled)}
              >
                <TooltipSlider
                  label="Chromatic Dispersion"
                  tooltip="Splits white light into spectral rainbow hues by varying IOR across RGB wavelengths."
                  value={selected.dispersion}
                  min={0.0}
                  max={0.5}
                  step={0.01}
                  onChange={(dispersion) => onUpdateMaterial(selected.id, { dispersion })}
                />
                <div className="text-[10px] text-zinc-400">
                  Refractive bending uses <span className="text-zinc-200 font-mono">IOR {selected.IOR.toFixed(2)}</span> in Base Surface above.
                </div>
              </FeatureSwitchCard>

              <FeatureSwitchCard
                title="Subsurface Scattering (SSS)"
                subtitle="Internal light bleed for wax, jade & skin"
                enabled={featSSS}
                onToggle={(enabled) => toggleFeature(selected, 'subsurface', enabled)}
              >
                <TooltipSlider
                  label="Subsurface Weight"
                  tooltip="Blends diffuse reflection into volumetric random-walk scattering beneath the surface."
                  value={selected.subsurface}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={(subsurface) => onUpdateMaterial(selected.id, { subsurface })}
                />
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-zinc-400">Scatter Tint</span>
                  <input
                    type="color"
                    aria-label="Scatter Tint"
                    value={selected.subsurfaceColor}
                    onChange={(e) =>
                      onUpdateMaterial(selected.id, { subsurfaceColor: e.target.value })
                    }
                    className="w-7 h-5 rounded cursor-pointer bg-transparent border border-zinc-700"
                  />
                </div>
                <TooltipSlider
                  label="Scatter Radius"
                  tooltip="Mean free path depth light travels inside the volume before exiting."
                  value={selected.subsurfaceRadius}
                  min={0.05}
                  max={2.5}
                  step={0.05}
                  suffix="m"
                  onChange={(subsurfaceRadius) =>
                    onUpdateMaterial(selected.id, { subsurfaceRadius })
                  }
                />
                <TooltipSlider
                  label="SSS Anisotropy"
                  tooltip="Henyey-Greenstein phase bias: positive scatters forward, negative scatters back."
                  value={selected.subsurfaceAnisotropy}
                  min={-0.8}
                  max={0.8}
                  step={0.05}
                  onChange={(subsurfaceAnisotropy) =>
                    onUpdateMaterial(selected.id, { subsurfaceAnisotropy })
                  }
                />
              </FeatureSwitchCard>

              <FeatureSwitchCard
                title="Thin-Film Iridescence"
                subtitle="Interference rainbow sheen (bismuth, soap, oil)"
                enabled={featIridescence}
                onToggle={(enabled) => toggleFeature(selected, 'iridescence', enabled)}
              >
                <TooltipSlider
                  label="Iridescence"
                  tooltip="Blends thin-film optical interference tinting into specular reflections."
                  value={selected.iridescence}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={(iridescence) => onUpdateMaterial(selected.id, { iridescence })}
                />
                <TooltipSlider
                  label="Film Thickness"
                  tooltip="Physical nanometer thickness of the oxide or oil film, shifting rainbow hue bands."
                  value={selected.iridescenceThickness}
                  min={100}
                  max={900}
                  step={10}
                  suffix=" nm"
                  onChange={(iridescenceThickness) =>
                    onUpdateMaterial(selected.id, { iridescenceThickness })
                  }
                />
                <TooltipSlider
                  label="Film IOR"
                  tooltip="Refractive index of the thin coating layer affecting phase shift and contrast."
                  value={selected.iridescenceIOR}
                  min={1.1}
                  max={2.4}
                  step={0.01}
                  onChange={(iridescenceIOR) =>
                    onUpdateMaterial(selected.id, { iridescenceIOR })
                  }
                />
              </FeatureSwitchCard>

              <FeatureSwitchCard
                title="Cloth & Velvet Sheen"
                subtitle="Grazing Charlie microfiber fuzz"
                enabled={featSheen}
                onToggle={(enabled) => toggleFeature(selected, 'sheen', enabled)}
              >
                <TooltipSlider
                  label="Sheen Weight"
                  tooltip="Adds soft grazing-angle microfiber scattering typical of velvet, felt, or dusty surfaces."
                  value={selected.sheen}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={(sheen) => onUpdateMaterial(selected.id, { sheen })}
                />
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-zinc-400">Sheen Rim Tint</span>
                  <input
                    type="color"
                    aria-label="Sheen Rim Tint"
                    value={selected.sheenColor}
                    onChange={(e) => onUpdateMaterial(selected.id, { sheenColor: e.target.value })}
                    className="w-7 h-5 rounded cursor-pointer bg-transparent border border-zinc-700"
                  />
                </div>
                <TooltipSlider
                  label="Sheen Roughness"
                  tooltip="Controls how tight or broad the grazing velvet rim highlight appears."
                  value={selected.sheenRoughness}
                  min={0.05}
                  max={1}
                  step={0.01}
                  onChange={(sheenRoughness) => onUpdateMaterial(selected.id, { sheenRoughness })}
                />
              </FeatureSwitchCard>

              <FeatureSwitchCard
                title="Brushed Anisotropy"
                subtitle="Directional stretched highlights"
                enabled={featAnisotropy}
                onToggle={(enabled) => toggleFeature(selected, 'anisotropy', enabled)}
              >
                <TooltipSlider
                  label="Anisotropy"
                  tooltip="Stretches specular highlights along surface tangents to simulate brushed metal grain."
                  value={selected.anisotropy}
                  min={0}
                  max={0.98}
                  step={0.01}
                  onChange={(anisotropy) => onUpdateMaterial(selected.id, { anisotropy })}
                />
                <TooltipSlider
                  label="Brush Rotation"
                  tooltip="Rotates the anisotropic grain direction around the surface normal."
                  value={Math.round(selected.anisotropyRotation * 360)}
                  min={0}
                  max={360}
                  step={5}
                  suffix="°"
                  onChange={(deg) =>
                    onUpdateMaterial(selected.id, { anisotropyRotation: deg / 360 })
                  }
                />
              </FeatureSwitchCard>

              <FeatureSwitchCard
                title="Metallic Flakes"
                subtitle="Color, regularity & procedural normal map"
                enabled={featFlakes}
                onToggle={(enabled) => toggleFeature(selected, 'flakes', enabled)}
              >
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-zinc-400">Flake Color</span>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-zinc-400">
                      {selected.flakeColor ?? '#e2e8f0'}
                    </span>
                    <input
                      type="color"
                      aria-label="Flake Color"
                      value={selected.flakeColor ?? '#e2e8f0'}
                      onChange={(e) =>
                        onUpdateMaterial(selected.id, { flakeColor: e.target.value })
                      }
                      className="w-7 h-5 rounded cursor-pointer bg-transparent border border-zinc-700"
                    />
                  </div>
                </div>
                <TooltipSlider
                  label="Flake Density"
                  tooltip="Controls the coverage and sparkle glint strength of embedded metallic flakes."
                  value={selected.flakeAmount}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={(flakeAmount) => onUpdateMaterial(selected.id, { flakeAmount })}
                />
                <TooltipSlider
                  label="Flake Fineness"
                  tooltip="Spatial grain fineness of metallic flakes: higher values produce finer, denser shimmer."
                  value={selected.flakeScale}
                  min={10}
                  max={600}
                  step={5}
                  onChange={(flakeScale) => onUpdateMaterial(selected.id, { flakeScale })}
                />
                <TooltipSlider
                  label="Flake Irregularity"
                  tooltip="0 = uniform regular grid of circular flakes; 1 = irregular warped Voronoi shards and fine dust."
                  value={selected.flakeIrregularity ?? 0.85}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={(flakeIrregularity) =>
                    onUpdateMaterial(selected.id, { flakeIrregularity })
                  }
                />
                <TooltipSlider
                  label="Flake Normal Strength"
                  tooltip="Adjusts the relief strength of the generated flake normal map in shading and Normals buffer view (4)."
                  value={selected.flakeNormalStrength ?? 1.0}
                  min={0}
                  max={2}
                  step={0.05}
                  onChange={(flakeNormalStrength) =>
                    onUpdateMaterial(selected.id, { flakeNormalStrength })
                  }
                />
                <div className="pt-1 border-t border-zinc-800/70 space-y-1.5">
                  <button
                    type="button"
                    disabled={generatingFlakeNormal}
                    onClick={async () => {
                      setGeneratingFlakeNormal(true);
                      try {
                        const result = await onGenerateFlakeNormalMap(selected.id);
                        if (result) {
                          setFlakeNormalMapPreview({ objectId: selected.id, ...result });
                        }
                      } finally {
                        setGeneratingFlakeNormal(false);
                      }
                    }}
                    className="w-full py-1.5 px-2 rounded bg-zinc-900 hover:bg-zinc-800 disabled:opacity-50 border border-zinc-700/80 text-[11px] font-medium text-zinc-200 flex items-center justify-center gap-1.5 transition"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-amber-400" />
                    {generatingFlakeNormal ? 'Generating Normal Map...' : 'Generate Normal Map'}
                  </button>
                  {flakeNormalMapPreview && flakeNormalMapPreview.objectId === selected.id && (
                    <div className="flex items-center gap-2 p-1.5 rounded bg-zinc-950/80 border border-zinc-800">
                      <img
                        src={flakeNormalMapPreview.previewUrl}
                        alt="Generated Flake Normal Map"
                        className="w-10 h-10 rounded border border-zinc-700 object-cover shrink-0"
                      />
                      <div className="flex-1 min-w-0 space-y-1">
                        <div className="text-[10px] text-zinc-300 truncate">
                          Seamless 1024×1024 Normal Map
                        </div>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => {
                              const bytes = new Uint8Array(flakeNormalMapPreview.pngBytes);
                              const blob = new Blob([bytes.buffer], { type: 'image/png' });
                              const url = URL.createObjectURL(blob);
                              const a = document.createElement('a');
                              a.href = url;
                              a.download = flakeNormalMapPreview.filename;
                              a.click();
                              URL.revokeObjectURL(url);
                            }}
                            className="px-1.5 py-0.5 rounded bg-zinc-800 hover:bg-zinc-700 text-[10px] text-zinc-200 inline-flex items-center gap-1"
                          >
                            <Download className="w-2.5 h-2.5" />
                            PNG
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              onUpdateMaterial(selected.id, {
                                enableSurfaceMaps: true,
                                normalMapId: flakeNormalMapPreview.layerId,
                              })
                            }
                            className="px-1.5 py-0.5 rounded bg-amber-500/20 hover:bg-amber-500/30 border border-amber-500/40 text-[10px] text-amber-300"
                          >
                            Apply to Normal Slot
                          </button>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </FeatureSwitchCard>

              <FeatureSwitchCard
                title="Thin-Shell Translucency"
                subtitle="Backlit diffuse glow for leaves & paper"
                enabled={featTranslucency}
                onToggle={(enabled) => toggleFeature(selected, 'translucency', enabled)}
              >
                <TooltipSlider
                  label="Backlit Translucency"
                  tooltip="Fraction of diffuse light transmitted through thin shells like foliage, paper, or lampshades."
                  value={selected.translucency}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={(translucency) => onUpdateMaterial(selected.id, { translucency })}
                />
              </FeatureSwitchCard>

              <FeatureSwitchCard
                title="Retroreflection"
                subtitle="View-aligned cat-eye bounce"
                enabled={featRetro}
                onToggle={(enabled) => toggleFeature(selected, 'retroreflection', enabled)}
              >
                <TooltipSlider
                  label="Retroreflection"
                  tooltip="Reflects incoming light back toward the camera/source like safety tape or road reflectors."
                  value={selected.retroreflection}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={(retroreflection) =>
                    onUpdateMaterial(selected.id, { retroreflection })
                  }
                />
              </FeatureSwitchCard>

              <FeatureSwitchCard
                title="Emission & Beam Focus"
                subtitle="Area light emitter & spotlight collimation"
                enabled={featEmission}
                onToggle={(enabled) => toggleFeature(selected, 'emission', enabled)}
              >
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-zinc-400">Emission Color</span>
                  <input
                    type="color"
                    aria-label="Emission Color"
                    value={selected.emissionColor}
                    onChange={(e) =>
                      onUpdateMaterial(selected.id, { emissionColor: e.target.value })
                    }
                    className="w-7 h-5 rounded cursor-pointer bg-transparent border border-zinc-700"
                  />
                </div>
                <TooltipSlider
                  label="Emission Intensity"
                  tooltip="Radiant luminance multiplier emitted by this object into global illumination and NEE."
                  value={selected.emissionIntensity}
                  min={0}
                  max={100}
                  step={0.5}
                  onChange={(emissionIntensity) =>
                    onUpdateMaterial(selected.id, { emissionIntensity })
                  }
                />
                <TooltipSlider
                  label="Focus Power (Collimation)"
                  tooltip="Narrows emitted light into a directional spotlight lobe along the surface normal."
                  value={selected.focusPower}
                  min={0}
                  max={100}
                  step={1}
                  onChange={(focusPower) => onUpdateMaterial(selected.id, { focusPower })}
                />
              </FeatureSwitchCard>

              <FeatureSwitchCard
                title="3D Procedural Texture"
                subtitle="Checker, marble, wood, noise, scratches, grass, gravel & fabric"
                enabled={featProcedural}
                onToggle={(enabled) => toggleFeature(selected, 'procedural', enabled)}
              >
                {(() => {
                  const activeProc: ProceduralTexType =
                    selected.proceduralTexType === 'none'
                      ? 'marble'
                      : selected.proceduralTexType;
                  const hasMicroControls =
                    activeProc === 'scratches' ||
                    activeProc === 'grass' ||
                    activeProc === 'gravel' ||
                    activeProc === 'fabric';
                  const color2Label =
                    activeProc === 'scratches'
                      ? 'Scratch Color'
                      : activeProc === 'grass'
                        ? 'Grass Blade Color'
                        : activeProc === 'gravel'
                          ? 'Rock Color'
                          : activeProc === 'fabric'
                            ? 'Weft Thread Color'
                            : 'Secondary Color';
                  const densityMeta =
                    activeProc === 'scratches'
                      ? {
                          label: 'Scratch Amount',
                          tooltip: 'Controls how many scratches cover the surface.',
                        }
                      : activeProc === 'grass'
                        ? {
                            label: 'Blade Density',
                            tooltip: 'Controls grass blade coverage versus the base ground color.',
                          }
                        : activeProc === 'gravel'
                          ? {
                              label: 'Rock Density',
                              tooltip: 'Controls how tightly packed the gravel rocks are on the surface.',
                            }
                          : {
                              label: 'Weave Density',
                              tooltip: 'Controls thread count and weave tightness across the fabric.',
                            };
                  const sizeMeta =
                    activeProc === 'scratches'
                      ? {
                          label: 'Scratch Size',
                          tooltip: 'Adjusts length and thickness of individual scratches.',
                        }
                      : activeProc === 'grass'
                        ? {
                            label: 'Blade Size',
                            tooltip: 'Adjusts grass blade width and length.',
                          }
                        : activeProc === 'gravel'
                          ? {
                              label: 'Rock Size',
                              tooltip: 'Adjusts pebble diameter inside each cellular pocket.',
                            }
                          : {
                              label: 'Thread Size',
                              tooltip: 'Adjusts thickness of individual warp and weft yarns.',
                            };
                  const irregMeta =
                    activeProc === 'scratches'
                      ? {
                          label: 'Scratch Irregularity',
                          tooltip: 'Blends between parallel brushed scratches and chaotic curved gouges.',
                        }
                      : activeProc === 'grass'
                        ? {
                            label: 'Blade Irregularity',
                            tooltip: 'Adds organic clumping, wind swirl, and blade curl.',
                          }
                        : activeProc === 'gravel'
                          ? {
                              label: 'Rock Irregularity',
                              tooltip: 'Shifts stones from smooth rounded pebbles to jagged angular gravel.',
                            }
                          : {
                              label: 'Weave Irregularity',
                              tooltip: 'Adds natural linen slub and hand-woven fiber variation.',
                            };
                  return (
                    <>
                      <div className="space-y-1">
                        <span className="text-[11px] text-zinc-400 block">Pattern</span>
                        <select
                          aria-label="Procedural Pattern"
                          value={activeProc}
                          onChange={(e) =>
                            onUpdateMaterial(selected.id, {
                              enableProceduralTex: true,
                              proceduralTexType: e.target.value as ProceduralTexType,
                            })
                          }
                          className="w-full bg-zinc-900 border border-zinc-800 rounded px-2 py-1 text-xs text-zinc-200 focus:outline-none focus:border-amber-500"
                        >
                          <option value="checker">3D Checker Tiles</option>
                          <option value="marble">Veined Marble</option>
                          <option value="wood">Wood Grain Rings</option>
                          <option value="noise">Turbulent Noise</option>
                          <option value="scratches">Surface Scratches</option>
                          <option value="grass">Grass Blades</option>
                          <option value="gravel">Gravel Stones</option>
                          <option value="fabric">Woven Fabric</option>
                        </select>
                      </div>
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-zinc-400">{color2Label}</span>
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-zinc-400">{selected.proceduralColor2}</span>
                          <input
                            type="color"
                            aria-label="Procedural Secondary Color"
                            value={selected.proceduralColor2}
                            onChange={(e) =>
                              onUpdateMaterial(selected.id, { proceduralColor2: e.target.value })
                            }
                            className="w-7 h-5 rounded cursor-pointer bg-transparent border border-zinc-700"
                          />
                        </div>
                      </div>
                      <TooltipSlider
                        label="Pattern Scale"
                        tooltip="Adjusts the overall spatial frequency of the 3D procedural pattern."
                        value={selected.proceduralScale}
                        min={0.2}
                        max={20}
                        step={0.2}
                        onChange={(proceduralScale) =>
                          onUpdateMaterial(selected.id, { proceduralScale })
                        }
                      />
                      <TooltipSlider
                        label="Pattern Seed"
                        tooltip="Reshapes the procedural pattern layout without changing scale."
                        value={selected.proceduralSeed ?? 0}
                        min={0}
                        max={100}
                        step={1}
                        onChange={(proceduralSeed) =>
                          onUpdateMaterial(selected.id, { proceduralSeed })
                        }
                      />
                      {hasMicroControls && (
                        <>
                          <TooltipSlider
                            label={densityMeta.label}
                            tooltip={densityMeta.tooltip}
                            value={selected.proceduralDensity ?? 0.55}
                            min={0}
                            max={1}
                            step={0.01}
                            onChange={(proceduralDensity) =>
                              onUpdateMaterial(selected.id, { proceduralDensity })
                            }
                          />
                          <TooltipSlider
                            label={sizeMeta.label}
                            tooltip={sizeMeta.tooltip}
                            value={selected.proceduralDetailSize ?? 0.5}
                            min={0}
                            max={1}
                            step={0.01}
                            onChange={(proceduralDetailSize) =>
                              onUpdateMaterial(selected.id, { proceduralDetailSize })
                            }
                          />
                          <TooltipSlider
                            label={irregMeta.label}
                            tooltip={irregMeta.tooltip}
                            value={selected.proceduralIrregularity ?? 0.6}
                            min={0}
                            max={1}
                            step={0.01}
                            onChange={(proceduralIrregularity) =>
                              onUpdateMaterial(selected.id, { proceduralIrregularity })
                            }
                          />
                        </>
                      )}
                      <TooltipSlider
                        label="Bump Relief"
                        tooltip="Perturbs surface normals using the 3D procedural field for physical tactile micro-relief."
                        value={selected.proceduralBump}
                        min={0}
                        max={2}
                        step={0.05}
                        onChange={(proceduralBump) =>
                          onUpdateMaterial(selected.id, { proceduralBump })
                        }
                      />
                      <TooltipSlider
                        label="Roughness Variation"
                        tooltip="Modulates surface roughness across veins, blades, rocks, threads, or scratches."
                        value={selected.proceduralRoughnessMod}
                        min={-0.5}
                        max={0.5}
                        step={0.02}
                        onChange={(proceduralRoughnessMod) =>
                          onUpdateMaterial(selected.id, { proceduralRoughnessMod })
                        }
                      />
                    </>
                  );
                })()}
              </FeatureSwitchCard>

              <FeatureSwitchCard
                title="PBR Surface Maps"
                subtitle="Uploaded albedo, normal, roughness & metallic maps"
                enabled={featSurfaceMaps}
                onToggle={(enabled) => toggleFeature(selected, 'surfaceMaps', enabled)}
              >
                <SurfaceMapSlot
                  label="Albedo Map"
                  channel="albedo"
                  activeId={selected.albedoMapId}
                  entries={uploadedTextures.albedo}
                  onSelect={(albedoMapId) => onUpdateMaterial(selected.id, { albedoMapId })}
                  onUpload={(channel, file) => onUploadSurfaceTexture(selected.id, channel, file)}
                />
                <SurfaceMapSlot
                  label="Normal Map"
                  channel="normal"
                  activeId={selected.normalMapId}
                  entries={uploadedTextures.normal}
                  onSelect={(normalMapId) => onUpdateMaterial(selected.id, { normalMapId })}
                  onUpload={(channel, file) => onUploadSurfaceTexture(selected.id, channel, file)}
                />
                <SurfaceMapSlot
                  label="Roughness Map"
                  channel="roughness"
                  activeId={selected.roughnessMapId}
                  entries={uploadedTextures.roughness}
                  onSelect={(roughnessMapId) => onUpdateMaterial(selected.id, { roughnessMapId })}
                  onUpload={(channel, file) => onUploadSurfaceTexture(selected.id, channel, file)}
                />
                <SurfaceMapSlot
                  label="Metallic Map"
                  channel="metallic"
                  activeId={selected.metallicMapId}
                  entries={uploadedTextures.metallic}
                  onSelect={(metallicMapId) => onUpdateMaterial(selected.id, { metallicMapId })}
                  onUpload={(channel, file) => onUploadSurfaceTexture(selected.id, channel, file)}
                />
                <TooltipSlider
                  label="UV Tiling X"
                  tooltip="Repeats uploaded image textures horizontally across the U coordinate."
                  value={selected.tiling[0]}
                  min={0.1}
                  max={12}
                  step={0.1}
                  onChange={(tx) =>
                    onUpdateMaterial(selected.id, { tiling: [tx, selected.tiling[1]] })
                  }
                />
                <TooltipSlider
                  label="UV Tiling Y"
                  tooltip="Repeats uploaded image textures vertically across the V coordinate."
                  value={selected.tiling[1]}
                  min={0.1}
                  max={12}
                  step={0.1}
                  onChange={(ty) =>
                    onUpdateMaterial(selected.id, { tiling: [selected.tiling[0], ty] })
                  }
                />
              </FeatureSwitchCard>
            </div>
          </>
        )}
      </div>
    </aside>
  );
};
