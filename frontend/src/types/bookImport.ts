export type BookImportExtractMode = "full" | "tail" | "range";
export type BookImportAnalysisMode = "ai_freehand" | "fast_rule";

export interface BookImportWarning {
  code: string;
  message: string;
  level: "info" | "warning";
}

export interface BookImportNovelDraft {
  title: string;
  subtitle: string;
  genre: string;
  tags: string[];
  introduction: string;
  summary: string;
  core_seed: string;
  worldview: string;
  writing_style: string;
  narrative_pov: string;
  era_background: string;
  plot: string;
  tone: string;
  target_audience: string;
  core_idea: string;
  number_of_chapters: number;
  words_per_chapter: number;
}

export interface BookImportVolumePlanDraft {
  goal: string;
  premise: string;
  major_conflict: string;
  key_turning_points: string[];
  start_state: string;
  end_state: string;
}

export interface BookImportFactionDraft {
  name: string;
  faction_type: string;
  positioning: string;
  organization_style: string;
  core_values: string[];
  is_public: boolean;
  actual_goal: string;
  public_stance: string;
  power_level: number;
  resources: string[];
  influence_scope: string;
  story_status: "active" | "dormant" | "dissolved";
  conflict_with_mainline: string;
}

export interface BookImportCharacterDraft {
  name: string;
  aliases: string[];
  role_type: "protagonist" | "deuteragonist" | "antagonist" | "supporting" | "minor";
  importance_level: "core" | "major" | "supporting" | "background";
  is_core_character: boolean;
  gender: string;
  age_group: string;
  race: string;
  identity: string;
  appearance: string;
  personality: string;
  core_desire: string;
  core_fear: string;
  strengths: string[];
  weaknesses: string[];
  abilities: string[];
  psychological_state: string;
  public_state: string;
  hidden_state: string;
  actual_goal: string;
  story_function: string;
  growth_direction: string;
  conflict_with_mainline: string;
}

export interface BookImportLocationDraft {
  name: string;
  location_type: string;
  description: string;
  environment: string;
  atmosphere: string;
  story_function: string;
}

export interface BookImportItemDraft {
  name: string;
  item_type: string;
  description: string;
  owner_character_name: string;
  lifecycle_status: string;
  story_function: string;
}

export interface BookImportWorldRuleDraft {
  name: string;
  category: string;
  statement: string;
  enforcement: string;
  costs_and_consequences: string[];
  priority: number;
}

export interface BookImportForeshadowingDraft {
  title: string;
  content: string;
  target_effect: string;
}

export interface BookImportNextChapterDraft {
  title: string;
  goal: string;
  start_state: string;
  end_state: string;
  beats: string[];
  must_include: string[];
  must_avoid: string[];
}

export interface BookImportAIExtraction {
  novel: BookImportNovelDraft;
  volume_plan: BookImportVolumePlanDraft;
  factions: BookImportFactionDraft[];
  characters: BookImportCharacterDraft[];
  locations: BookImportLocationDraft[];
  items: BookImportItemDraft[];
  world_rules: BookImportWorldRuleDraft[];
  foreshadowings: BookImportForeshadowingDraft[];
  last_chapter_summary: string;
  next_chapter: BookImportNextChapterDraft;
}

export interface BookImportVolumePreview {
  order_index: number;
  title: string;
  arc_count: number;
  scene_count: number;
  chapter_count: number;
  word_count: number;
}

export interface BookImportChapterPreview {
  source_index: number;
  volume_index: number;
  volume_title: string;
  title: string;
  word_count: number;
  head_excerpt: string;
  tail_excerpt: string;
}

export interface BookImportPreviewResponse {
  preview_id: string;
  filename: string;
  encoding: string;
  extract_mode: BookImportExtractMode;
  analysis_mode: BookImportAnalysisMode;
  used_ai_extraction: boolean;
  used_fallback_split: boolean;
  total_detected_chapters: number;
  selected_chapter_count: number;
  total_selected_words: number;
  volumes: BookImportVolumePreview[];
  chapters: BookImportChapterPreview[];
  extraction: BookImportAIExtraction;
  warnings: BookImportWarning[];
}

export interface BookImportApplyRequest {
  preview_id: string;
  extraction: BookImportAIExtraction;
  excluded_source_indices: number[];
  create_next_chapter_placeholder: boolean;
  ensure_writing_ready: boolean;
  activate_freehand_preset: boolean;
}

export interface BookImportApplyResponse {
  novel_id: string;
  novel_title: string;
  ready_for_world_and_volume: boolean;
  volumes_created: number;
  arcs_created: number;
  scenes_created: number;
  chapters_created: number;
  total_words: number;
  factions_created: number;
  characters_created: number;
  locations_created: number;
  items_created: number;
  world_rules_created: number;
  foreshadowings_created: number;
  next_chapter_id: string | null;
  last_imported_chapter_id: string | null;
  freehand_preset_activated: boolean;
  warnings: BookImportWarning[];
}
