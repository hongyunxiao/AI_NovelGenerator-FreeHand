"use client";

import { useRef, useState } from "react";
import { useTranslations } from "next-intl";
import { Button } from "@heroui/react";
import { apiDelete, apiPost, apiPostForm } from "@/lib/api";
import type {
  BookImportAIExtraction,
  BookImportAnalysisMode,
  BookImportApplyRequest,
  BookImportApplyResponse,
  BookImportExtractMode,
  BookImportPreviewResponse,
} from "@/types/bookImport";

interface TxtBookImportPanelProps {
  onImported: (result: BookImportApplyResponse) => void;
}

const INPUT_CLASS =
  "min-h-10 w-full rounded-xl border border-border bg-background/80 px-3 py-2 text-sm text-foreground outline-none transition-[border-color,box-shadow] focus:border-accent focus:ring-2 focus:ring-accent/15";
const TEXTAREA_CLASS =
  "min-h-20 w-full resize-y rounded-xl border border-border bg-background/80 px-3 py-2 text-sm leading-6 text-foreground outline-none transition-[border-color,box-shadow] focus:border-accent focus:ring-2 focus:ring-accent/15";

type InputSource = "file" | "paste";
type PreviewTab = "settings" | "chapters" | "entities";

function makeIdempotencyKey(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `txt-import-${crypto.randomUUID()}`;
  }
  return `txt-import-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export default function TxtBookImportPanel({ onImported }: TxtBookImportPanelProps) {
  const t = useTranslations("bookImport");

  // Step 1: upload & parse parameters
  const [inputSource, setInputSource] = useState<InputSource>("file");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [pastedTitle, setPastedTitle] = useState("");
  const [pastedContent, setPastedContent] = useState("");
  const [extractMode, setExtractMode] = useState<BookImportExtractMode>("full");
  const [tailCount, setTailCount] = useState(20);
  const [rangeStart, setRangeStart] = useState(1);
  const [rangeEnd, setRangeEnd] = useState(50);
  const [analysisMode, setAnalysisMode] = useState<BookImportAnalysisMode>("ai_freehand");
  const [chaptersPerArc, setChaptersPerArc] = useState(10);
  const [chaptersPerScene, setChaptersPerScene] = useState(5);
  const [enableWeakHeadings, setEnableWeakHeadings] = useState(false);
  const [createNextPlaceholder, setCreateNextPlaceholder] = useState(true);
  const [activateFreehand, setActivateFreehand] = useState(true);
  const [showAdvanced, setShowAdvanced] = useState(false);

  // Step 2: preview & apply state
  const [preview, setPreview] = useState<BookImportPreviewResponse | null>(null);
  const [extraction, setExtraction] = useState<BookImportAIExtraction | null>(null);
  const [excludedIndices, setExcludedIndices] = useState<number[]>([]);
  const [expandedChapter, setExpandedChapter] = useState<number | null>(null);
  const [previewTab, setPreviewTab] = useState<PreviewTab>("settings");
  const [parsing, setParsing] = useState(false);
  const [applying, setApplying] = useState(false);
  const [error, setError] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const applyKeyRef = useRef<string | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    setSelectedFile(file);
    setError("");
  };

  const handlePreview = async () => {
    setError("");
    if (inputSource === "file" && !selectedFile) {
      setError(t("fileRequired"));
      return;
    }
    if (inputSource === "paste" && !pastedContent.trim()) {
      setError(t("pasteRequired"));
      return;
    }
    try {
      setParsing(true);
      let res: BookImportPreviewResponse;
      if (inputSource === "file" && selectedFile) {
        const form = new FormData();
        form.append("file", selectedFile);
        form.append("extract_mode", extractMode);
        form.append("tail_chapter_count", String(tailCount));
        if (extractMode === "range") {
          form.append("range_start", String(rangeStart));
          form.append("range_end", String(rangeEnd));
        }
        form.append("chapters_per_arc", String(chaptersPerArc));
        form.append("chapters_per_scene", String(chaptersPerScene));
        form.append("enable_weak_headings", String(enableWeakHeadings));
        form.append("analysis_mode", analysisMode);
        res = await apiPostForm<BookImportPreviewResponse>("/api/book-import/preview", form);
      } else {
        const filename = `${(pastedTitle.trim() || "pasted_novel").replace(/\.txt$/i, "")}.txt`;
        res = await apiPost<BookImportPreviewResponse>("/api/book-import/preview-text", {
          filename,
          content: pastedContent,
          extract_mode: extractMode,
          tail_chapter_count: tailCount,
          range_start: extractMode === "range" ? rangeStart : null,
          range_end: extractMode === "range" ? rangeEnd : null,
          chapters_per_arc: chaptersPerArc,
          chapters_per_scene: chaptersPerScene,
          enable_weak_headings: enableWeakHeadings,
          analysis_mode: analysisMode,
        });
      }
      setPreview(res);
      setExtraction(res.extraction);
      setExcludedIndices([]);
      setExpandedChapter(null);
      setPreviewTab("settings");
      applyKeyRef.current = makeIdempotencyKey();
    } catch (err) {
      setError(err instanceof Error ? err.message : t("previewFailed"));
    } finally {
      setParsing(false);
    }
  };

  const handleReset = async () => {
    if (preview) {
      void apiDelete(`/api/book-import/preview/${preview.preview_id}`).catch(() => {});
    }
    setPreview(null);
    setExtraction(null);
    setExcludedIndices([]);
    setError("");
    applyKeyRef.current = null;
  };

  const toggleExcludeChapter = (sourceIndex: number) => {
    setExcludedIndices((prev) =>
      prev.includes(sourceIndex)
        ? prev.filter((idx) => idx !== sourceIndex)
        : [...prev, sourceIndex],
    );
  };

  const handleApply = async () => {
    if (!preview || !extraction) return;
    const keptCount = preview.chapters.length - excludedIndices.length;
    if (keptCount <= 0) {
      setError(t("atLeastOneChapter"));
      return;
    }
    try {
      setApplying(true);
      setError("");
      const key = applyKeyRef.current ?? makeIdempotencyKey();
      applyKeyRef.current = key;
      const payload: BookImportApplyRequest = {
        preview_id: preview.preview_id,
        extraction,
        excluded_source_indices: excludedIndices,
        create_next_chapter_placeholder: createNextPlaceholder,
        ensure_writing_ready: true,
        activate_freehand_preset: activateFreehand,
      };
      const result = await apiPost<BookImportApplyResponse>("/api/book-import/apply", payload, {
        headers: { "Idempotency-Key": key },
      });
      onImported(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : t("applyFailed"));
    } finally {
      setApplying(false);
    }
  };

  if (!preview || !extraction) {
    return (
      <div className="flex h-full min-h-0 flex-col overflow-y-auto px-4 py-5 sm:px-6">
        <div className="mx-auto w-full max-w-2xl space-y-5">
          <div>
            <h3 className="text-base font-semibold text-foreground">{t("heading")}</h3>
            <p className="mt-1 text-sm text-muted">{t("subtitle")}</p>
          </div>

          {/* Input source toggle */}
          <div className="inline-flex rounded-lg border border-border bg-background p-1">
            <button
              type="button"
              onClick={() => setInputSource("file")}
              className={`min-h-9 rounded-md px-3.5 text-sm font-medium transition-colors ${
                inputSource === "file" ? "bg-accent text-accent-foreground" : "text-muted hover:text-foreground"
              }`}
            >
              {t("sourceFile")}
            </button>
            <button
              type="button"
              onClick={() => setInputSource("paste")}
              className={`min-h-9 rounded-md px-3.5 text-sm font-medium transition-colors ${
                inputSource === "paste" ? "bg-accent text-accent-foreground" : "text-muted hover:text-foreground"
              }`}
            >
              {t("sourcePaste")}
            </button>
          </div>

          {inputSource === "file" ? (
            <div
              onClick={() => fileInputRef.current?.click()}
              className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-border bg-background/60 px-6 py-8 text-center transition-colors hover:border-accent"
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".txt,text/plain"
                className="hidden"
                onChange={handleFileChange}
              />
              <p className="text-sm font-medium text-foreground">
                {selectedFile ? selectedFile.name : t("dropzonePrompt")}
              </p>
              <p className="mt-1 text-xs text-muted">
                {selectedFile
                  ? `${(selectedFile.size / 1024).toFixed(1)} KB`
                  : t("dropzoneHint")}
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-muted">{t("pasteTitleLabel")}</label>
                <input
                  type="text"
                  value={pastedTitle}
                  onChange={(e) => setPastedTitle(e.target.value)}
                  placeholder={t("pasteTitlePlaceholder")}
                  className={INPUT_CLASS}
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-muted">{t("pasteContentLabel")}</label>
                <textarea
                  rows={8}
                  value={pastedContent}
                  onChange={(e) => setPastedContent(e.target.value)}
                  placeholder={t("pasteContentPlaceholder")}
                  className={TEXTAREA_CLASS}
                />
              </div>
            </div>
          )}

          {/* Analysis Mode */}
          <div className="grid gap-3 sm:grid-cols-2">
            <button
              type="button"
              onClick={() => setAnalysisMode("ai_freehand")}
              className={`rounded-xl border p-3.5 text-left transition-colors ${
                analysisMode === "ai_freehand"
                  ? "border-accent bg-accent/10"
                  : "border-border bg-background/50 hover:border-accent/50"
              }`}
            >
              <div className="text-sm font-semibold text-foreground">{t("modeAiFreehandTitle")}</div>
              <div className="mt-1 text-xs text-muted">{t("modeAiFreehandDesc")}</div>
            </button>
            <button
              type="button"
              onClick={() => setAnalysisMode("fast_rule")}
              className={`rounded-xl border p-3.5 text-left transition-colors ${
                analysisMode === "fast_rule"
                  ? "border-accent bg-accent/10"
                  : "border-border bg-background/50 hover:border-accent/50"
              }`}
            >
              <div className="text-sm font-semibold text-foreground">{t("modeFastRuleTitle")}</div>
              <div className="mt-1 text-xs text-muted">{t("modeFastRuleDesc")}</div>
            </button>
          </div>

          {/* Extract Scope */}
          <div className="space-y-2 rounded-xl border border-border bg-background/50 p-4">
            <div className="text-xs font-semibold text-muted">{t("scopeLabel")}</div>
            <div className="flex flex-wrap gap-2">
              {(["full", "tail", "range"] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setExtractMode(mode)}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                    extractMode === mode
                      ? "border-accent bg-accent text-accent-foreground"
                      : "border-border bg-surface text-muted hover:text-foreground"
                  }`}
                >
                  {t(`scope_${mode}`)}
                </button>
              ))}
            </div>
            {extractMode === "tail" && (
              <div className="flex items-center gap-2 pt-2 text-xs text-muted">
                <span>{t("tailCountLabel")}</span>
                <input
                  type="number"
                  min={1}
                  max={500}
                  value={tailCount}
                  onChange={(e) => setTailCount(Math.max(1, Number(e.target.value) || 20))}
                  className="w-24 rounded-lg border border-border bg-surface px-2.5 py-1 text-sm text-foreground"
                />
              </div>
            )}
            {extractMode === "range" && (
              <div className="flex flex-wrap items-center gap-2 pt-2 text-xs text-muted">
                <span>{t("rangeStartLabel")}</span>
                <input
                  type="number"
                  min={1}
                  value={rangeStart}
                  onChange={(e) => setRangeStart(Math.max(1, Number(e.target.value) || 1))}
                  className="w-24 rounded-lg border border-border bg-surface px-2.5 py-1 text-sm text-foreground"
                />
                <span>{t("rangeEndLabel")}</span>
                <input
                  type="number"
                  min={1}
                  value={rangeEnd}
                  onChange={(e) => setRangeEnd(Math.max(1, Number(e.target.value) || 50))}
                  className="w-24 rounded-lg border border-border bg-surface px-2.5 py-1 text-sm text-foreground"
                />
              </div>
            )}
          </div>

          {/* Continuation toggles */}
          <div className="space-y-2 rounded-xl border border-border bg-background/50 p-4 text-sm">
            <label className="flex items-center gap-2.5">
              <input
                type="checkbox"
                checked={createNextPlaceholder}
                onChange={(e) => setCreateNextPlaceholder(e.target.checked)}
                className="h-4 w-4 accent-accent"
              />
              <span className="text-foreground">{t("optionCreateNextChapter")}</span>
            </label>
            <label className="flex items-center gap-2.5">
              <input
                type="checkbox"
                checked={activateFreehand}
                onChange={(e) => setActivateFreehand(e.target.checked)}
                className="h-4 w-4 accent-accent"
              />
              <span className="text-foreground">{t("optionActivateFreehand")}</span>
            </label>
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="pt-1 text-xs text-accent hover:underline"
            >
              {showAdvanced ? t("hideAdvanced") : t("showAdvanced")}
            </button>
            {showAdvanced && (
              <div className="grid gap-3 pt-2 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs text-muted">{t("chaptersPerArc")}</label>
                  <input
                    type="number"
                    min={1}
                    max={200}
                    value={chaptersPerArc}
                    onChange={(e) => setChaptersPerArc(Math.max(1, Number(e.target.value) || 10))}
                    className={INPUT_CLASS}
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-muted">{t("chaptersPerScene")}</label>
                  <input
                    type="number"
                    min={1}
                    max={100}
                    value={chaptersPerScene}
                    onChange={(e) => setChaptersPerScene(Math.max(1, Number(e.target.value) || 5))}
                    className={INPUT_CLASS}
                  />
                </div>
                <label className="flex items-center gap-2 text-xs text-muted sm:col-span-2">
                  <input
                    type="checkbox"
                    checked={enableWeakHeadings}
                    onChange={(e) => setEnableWeakHeadings(e.target.checked)}
                    className="h-4 w-4 accent-accent"
                  />
                  <span>{t("enableWeakHeadings")}</span>
                </label>
              </div>
            )}
          </div>

          {error && (
            <p role="alert" className="rounded-xl border border-danger/30 bg-danger/10 px-3.5 py-2.5 text-sm text-danger">
              {error}
            </p>
          )}

          <div className="flex justify-end">
            <Button variant="primary" isDisabled={parsing} onPress={() => void handlePreview()}>
              {parsing ? t("parsing") : t("startPreview")}
            </Button>
          </div>
        </div>
      </div>
    );
  }

  const keptChapterCount = preview.chapters.length - excludedIndices.length;

  return (
    <div className="flex h-full min-h-0 flex-col overflow-hidden">
      {/* Top stats + sub-tabs */}
      <div className="shrink-0 space-y-3 border-b border-border px-4 py-3 sm:px-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-foreground">{t("previewHeading")}</h3>
            <p className="text-xs text-muted">
              {preview.filename} · {preview.encoding} · {preview.used_ai_extraction ? t("badgeAiExtracted") : t("badgeRuleExtracted")}
            </p>
          </div>
          <div className="flex flex-wrap gap-2 text-xs">
            <span className="rounded-lg bg-background px-2.5 py-1 text-foreground">
              {t("statVolumes", { count: preview.volumes.length })}
            </span>
            <span className="rounded-lg bg-background px-2.5 py-1 text-foreground">
              {t("statChapters", { selected: keptChapterCount, total: preview.total_detected_chapters })}
            </span>
            <span className="rounded-lg bg-background px-2.5 py-1 text-foreground">
              {t("statWords", { count: preview.total_selected_words.toLocaleString() })}
            </span>
          </div>
        </div>

        {preview.warnings.length > 0 && (
          <div className="space-y-1 rounded-xl border border-warning/30 bg-warning/10 px-3 py-2 text-xs text-foreground">
            {preview.warnings.slice(0, 4).map((w, idx) => (
              <p key={`${w.code}-${idx}`}>· {w.message}</p>
            ))}
          </div>
        )}

        <div className="inline-flex rounded-lg border border-border bg-background p-1">
          {(["settings", "chapters", "entities"] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              onClick={() => setPreviewTab(tab)}
              className={`min-h-8 rounded-md px-3 text-xs font-medium transition-colors ${
                previewTab === tab ? "bg-accent text-accent-foreground" : "text-muted hover:text-foreground"
              }`}
            >
              {t(`tab_${tab}`)}
            </button>
          ))}
        </div>
      </div>

      {/* Scrollable preview body */}
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4 sm:px-6">
        {previewTab === "settings" && (
          <div className="mx-auto max-w-2xl space-y-4">
            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-xs font-medium text-muted">{t("fieldTitle")}</label>
                <input
                  type="text"
                  value={extraction.novel.title}
                  onChange={(e) =>
                    setExtraction({
                      ...extraction,
                      novel: { ...extraction.novel, title: e.target.value },
                    })
                  }
                  className={INPUT_CLASS}
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-muted">{t("fieldGenre")}</label>
                <input
                  type="text"
                  value={extraction.novel.genre}
                  onChange={(e) =>
                    setExtraction({
                      ...extraction,
                      novel: { ...extraction.novel, genre: e.target.value },
                    })
                  }
                  className={INPUT_CLASS}
                />
              </div>
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-muted">{t("fieldWritingStyle")}</label>
              <textarea
                rows={2}
                value={extraction.novel.writing_style}
                onChange={(e) =>
                  setExtraction({
                    ...extraction,
                    novel: { ...extraction.novel, writing_style: e.target.value },
                  })
                }
                className={TEXTAREA_CLASS}
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-muted">{t("fieldWorldview")}</label>
              <textarea
                rows={3}
                value={extraction.novel.worldview}
                onChange={(e) =>
                  setExtraction({
                    ...extraction,
                    novel: { ...extraction.novel, worldview: e.target.value },
                  })
                }
                className={TEXTAREA_CLASS}
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-muted">{t("fieldPlot")}</label>
              <textarea
                rows={4}
                value={extraction.novel.plot}
                onChange={(e) =>
                  setExtraction({
                    ...extraction,
                    novel: { ...extraction.novel, plot: e.target.value },
                  })
                }
                className={TEXTAREA_CLASS}
              />
            </div>

            <div className="space-y-3 rounded-xl border border-accent/30 bg-accent/5 p-4">
              <div className="text-xs font-semibold text-accent">{t("nextChapterSection")}</div>
              <div>
                <label className="mb-1 block text-xs text-muted">{t("nextChapterTitle")}</label>
                <input
                  type="text"
                  value={extraction.next_chapter.title}
                  onChange={(e) =>
                    setExtraction({
                      ...extraction,
                      next_chapter: { ...extraction.next_chapter, title: e.target.value },
                    })
                  }
                  className={INPUT_CLASS}
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-muted">{t("nextChapterGoal")}</label>
                <textarea
                  rows={2}
                  value={extraction.next_chapter.goal}
                  onChange={(e) =>
                    setExtraction({
                      ...extraction,
                      next_chapter: { ...extraction.next_chapter, goal: e.target.value },
                    })
                  }
                  className={TEXTAREA_CLASS}
                />
              </div>
            </div>
          </div>
        )}

        {previewTab === "chapters" && (
          <div className="mx-auto max-w-3xl space-y-2">
            {preview.chapters.map((ch) => {
              const excluded = excludedIndices.includes(ch.source_index);
              const expanded = expandedChapter === ch.source_index;
              return (
                <div
                  key={ch.source_index}
                  className={`rounded-xl border p-3 transition-colors ${
                    excluded ? "border-border/50 bg-background/30 opacity-60" : "border-border bg-background/70"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <label className="flex min-w-0 flex-1 items-center gap-2.5">
                      <input
                        type="checkbox"
                        checked={!excluded}
                        onChange={() => toggleExcludeChapter(ch.source_index)}
                        className="h-4 w-4 shrink-0 accent-accent"
                      />
                      <span className="truncate text-sm font-medium text-foreground">
                        #{ch.source_index} {ch.title}
                      </span>
                    </label>
                    <div className="flex shrink-0 items-center gap-2 text-xs text-muted">
                      <span>{ch.volume_title}</span>
                      <span>{ch.word_count} 字</span>
                      <button
                        type="button"
                        onClick={() => setExpandedChapter(expanded ? null : ch.source_index)}
                        className="text-accent hover:underline"
                      >
                        {expanded ? t("collapseExcerpt") : t("expandExcerpt")}
                      </button>
                    </div>
                  </div>
                  {expanded && (
                    <div className="mt-2.5 space-y-2 border-t border-border pt-2 text-xs text-muted">
                      <p>
                        <strong className="text-foreground">{t("excerptHead")}：</strong>
                        {ch.head_excerpt}
                      </p>
                      <p>
                        <strong className="text-foreground">{t("excerptTail")}：</strong>
                        {ch.tail_excerpt}
                      </p>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {previewTab === "entities" && (
          <div className="mx-auto max-w-3xl space-y-4 text-sm">
            <section className="rounded-xl border border-border bg-background/60 p-4">
              <h4 className="text-xs font-semibold text-muted">
                {t("entityCharacters", { count: extraction.characters.length })}
              </h4>
              <div className="mt-2 grid gap-2 sm:grid-cols-2">
                {extraction.characters.map((ch, idx) => (
                  <div key={`${ch.name}-${idx}`} className="rounded-lg border border-border bg-surface p-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-foreground">{ch.name}</span>
                      <span className="rounded bg-accent/15 px-1.5 py-0.5 text-[11px] text-accent">
                        {ch.role_type}
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-muted">{ch.identity}</p>
                    {ch.psychological_state && (
                      <p className="mt-0.5 text-xs text-muted">{ch.psychological_state}</p>
                    )}
                  </div>
                ))}
              </div>
            </section>

            <section className="rounded-xl border border-border bg-background/60 p-4">
              <h4 className="text-xs font-semibold text-muted">
                {t("entityFactions", { count: extraction.factions.length })}
              </h4>
              <div className="mt-2 space-y-2">
                {extraction.factions.map((fac, idx) => (
                  <div key={`${fac.name}-${idx}`} className="rounded-lg border border-border bg-surface p-2.5">
                    <div className="font-medium text-foreground">{fac.name}</div>
                    <p className="mt-0.5 text-xs text-muted">{fac.positioning}</p>
                  </div>
                ))}
              </div>
            </section>

            <div className="grid gap-4 sm:grid-cols-2">
              <section className="rounded-xl border border-border bg-background/60 p-4">
                <h4 className="text-xs font-semibold text-muted">
                  {t("entityLocations", { count: extraction.locations.length })}
                </h4>
                <ul className="mt-2 space-y-1 text-xs text-muted">
                  {extraction.locations.length === 0
                    ? <li>{t("emptyList")}</li>
                    : extraction.locations.map((loc, idx) => (
                        <li key={`${loc.name}-${idx}`} className="text-foreground">
                          · {loc.name}（{loc.location_type}）
                        </li>
                      ))}
                </ul>
              </section>

              <section className="rounded-xl border border-border bg-background/60 p-4">
                <h4 className="text-xs font-semibold text-muted">
                  {t("entityItems", { count: extraction.items.length })}
                </h4>
                <ul className="mt-2 space-y-1 text-xs text-muted">
                  {extraction.items.length === 0
                    ? <li>{t("emptyList")}</li>
                    : extraction.items.map((item, idx) => (
                        <li key={`${item.name}-${idx}`} className="text-foreground">
                          · {item.name}（{item.lifecycle_status}）
                        </li>
                      ))}
                </ul>
              </section>
            </div>

            <section className="rounded-xl border border-border bg-background/60 p-4">
              <h4 className="text-xs font-semibold text-muted">
                {t("entityForeshadowings", { count: extraction.foreshadowings.length })}
              </h4>
              <ul className="mt-2 space-y-1.5 text-xs text-muted">
                {extraction.foreshadowings.length === 0
                  ? <li>{t("emptyList")}</li>
                  : extraction.foreshadowings.map((fs, idx) => (
                      <li key={`${fs.title}-${idx}`}>
                        <span className="font-medium text-foreground">{fs.title}：</span>
                        {fs.content}
                      </li>
                    ))}
              </ul>
            </section>
          </div>
        )}
      </div>

      {/* Bottom sticky action bar */}
      <div className="shrink-0 border-t border-border bg-surface px-4 py-3 sm:px-6">
        {error && (
          <p role="alert" className="mb-2.5 rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-xs text-danger">
            {error}
          </p>
        )}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Button variant="ghost" size="sm" isDisabled={applying} onPress={() => void handleReset()}>
            {t("reselect")}
          </Button>
          <Button variant="primary" isDisabled={applying} onPress={() => void handleApply()}>
            {applying ? t("applying") : t("confirmImport", { count: keptChapterCount })}
          </Button>
        </div>
      </div>
    </div>
  );
}
