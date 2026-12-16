import { useMemo, useRef, useState } from "react";
import { useSessionStorage } from "@mantine/hooks";
import {
  Group,
  NumberInput,
  Select,
  Stack,
  Text,
  TextInput,
  SegmentedControl,
  Anchor,
  Checkbox,
  CloseButton,
  Tooltip,
  Badge,
} from "@mantine/core";
import { IconSearch } from "@tabler/icons-react";
import AddPickerButton from "./AddPickerButton";
import { getModelColor, getModelStyle } from "../config/datasets";
import { useKeyboardShortcut } from "../hooks/useKeyboardShortcut";
import ShortcutHint from "./ShortcutHint";
import ModelInfo, { ModelInfoNote } from "./ModelInfo";
import { isEnsemble, isEnsembleEligible } from "../utils/modelInfo";
import {
  METRICS,
  getTargetMetrics,
  tint,
  versusBaseline,
} from "../utils/evaluation";
import { useModelScores } from "../hooks/useModelScores";
import { PENDING_NOTE } from "../utils/pendingForecasts";

// Marks a model whose forecast comes from an open hub PR, and links to it
const PendingBadge = ({ pending }) => (
  <Tooltip
    label={
      pending.merged
        ? `PR #${pending.pr} was merged after the site's last full update; shown from the PR until that update has it.`
        : `${PENDING_NOTE} Open PR #${pending.pr} on GitHub.`
    }
    multiline
    w={260}
    openDelay={200}
  >
    <Badge
      component="a"
      href={pending.url}
      target="_blank"
      rel="noopener noreferrer"
      size="xs"
      radius="sm"
      color="orange"
      variant="light"
      ml={6}
      style={{ cursor: "pointer", flexShrink: 0, textTransform: "none" }}
      onClick={(event) => event.stopPropagation()}
    >
      PR #{pending.pr}
    </Badge>
  </Tooltip>
);

const KIND_OPTIONS = [
  { value: "all", label: "Ensembles and others" },
  { value: "ensembles", label: "Ensembles only" },
  { value: "single", label: "No ensembles" },
];
const HUB_OPTIONS = [
  { value: "all", label: "In or out of hub ensemble" },
  { value: "in", label: "In hub ensemble" },
  { value: "out", label: "Not in hub ensemble" },
];
const PERIOD_OPTIONS = [
  { value: "season", label: "Whole season" },
  { value: "8", label: "Last 8 weeks" },
  { value: "selected", label: "Selected dates" },
];
const SCORED_DATES_NOTE = {
  8: (scored) => ` (last ${scored} forecast dates scored)`,
  selected: (scored, selected) =>
    ` (${scored} of ${selected} selected forecast dates)`,
};
const MIN_SUBMITTED_OPTIONS = ["0", "25", "50", "75", "90"].map((value) => ({
  value,
  label: value === "0" ? "Any % submitted" : `At least ${value}% submitted`,
}));

// Model picker under the chart: one filterable checklist, coloured like the
// chart's lines. "All" (the default, and while searching) lists every model
// so any of them can be toggled; "Selected" narrows it to what is plotted.
const ModelSelector = ({
  models = [],
  selectedModels = [],
  setSelectedModels,
  activeModels = null,
  // Map of model to a { label, title } superscript (MetroCast's ST / LT)
  modelTags = null,
  // Map of model to { pr, url }: forecasts from open hub PRs, not merged yet
  pendingModels = null,
  // Map of model to its hub metadata (metadata.json's model_info), and the
  // target shown: a model can be in the hub's ensemble for some targets only
  modelInfo = null,
  target = null,
  // Offer to show and sort by the models' scores: the page's own (loaded when
  // asked for), or these rows of evaluateModels
  showScores = false,
  scoreRows = null,
  allowMultiple = true,
  disabled = false,
  modelColorFn = null,
  colorSeed = null,
  showDashedNote = true,
  // Only used to word the "not available" tooltip
  selectedDates = [],
  // The key that jumps to the filter box: true is M, or pass another key
  // (Shift+M is "M") for a page with a second list. Off by default.
  keyboardShortcut = false,
  title = "Add models",
}) => {
  const [expanded, setExpanded] = useState(true);
  const [scope, setScope] = useState("all");
  const [search, setSearch] = useState("");
  // Kept for the browser session: the view remounts when the location changes
  const [options, setOptions] = useSessionStorage({
    key: "respilens-model-list",
    defaultValue: {
      kind: "all",
      hub: "all",
      metric: "",
      period: "season",
      minSubmitted: "0",
    },
    getInitialValueInEffect: false,
  });
  const setOption = (key, value) =>
    setOptions((current) => ({ ...current, [key]: value }));
  const [topCount, setTopCount] = useState(5);
  const metrics = target ? getTargetMetrics(target) : [];
  // A log score picked for admissions becomes the plain one for ED visits
  const metric = metrics.includes(options.metric)
    ? options.metric
    : (options.metric && metrics[0]) || null;
  const pageScores = useModelScores({
    isAvailable: showScores,
    isNeeded: Boolean(metric),
    target,
    selectedDates,
    period: options.period || "season",
    minSubmitted: Number(options.minSubmitted),
  });
  const hasScores = Boolean(scoreRows) || pageScores.hasScores;
  const scores = useMemo(
    () =>
      new Map(
        ((hasScores && metric && (scoreRows || pageScores.rows)) || [])
          .filter((row) => Number.isFinite(row[metric]))
          .map((row) => [row.model, row]),
      ),
    [hasScores, metric, scoreRows, pageScores.rows],
  );
  const searchRef = useRef(null);
  const shortcutKey = keyboardShortcut === true ? "m" : keyboardShortcut;
  useKeyboardShortcut(
    shortcutKey,
    () => {
      setExpanded(true);
      requestAnimationFrame(() => {
        searchRef.current?.scrollIntoView({
          block: "nearest",
          behavior: "smooth",
        });
        searchRef.current?.focus({ preventScroll: true });
      });
    },
    Boolean(shortcutKey) && !disabled && models.length > 0,
  );

  const colorFor = (model) =>
    modelColorFn
      ? modelColorFn(model)
      : getModelColor(model, { shownModels: selectedModels, colorSeed });
  // The peak chart draws points, so nothing on it is dashed
  const hasDashedLine =
    showDashedNote &&
    !modelColorFn &&
    selectedModels.some((model) => getModelStyle(model).dashed);

  const isActive = (model) => !activeModels || activeModels.has(model);
  const isSelected = (model) => selectedModels.includes(model);

  const query = search.toLowerCase().trim();
  // Searching always looks through every model
  const pool = query || scope === "all" ? models : selectedModels;
  const { kind, hub } = modelInfo ? options : { kind: "all", hub: "all" };
  const isFiltered = Boolean(query) || kind !== "all" || hub !== "all";
  const isMatch = (model) =>
    model.toLowerCase().includes(query) &&
    (kind === "all" ||
      isEnsemble(modelInfo[model]) === (kind === "ensembles")) &&
    (hub === "all" ||
      isEnsembleEligible(modelInfo[model], target) === (hub === "in"));
  // Best score first; models without one keep their order, after the others
  const getScore = (model) => scores.get(model)?.[metric] ?? Infinity;
  const visibleModels = pool
    .filter(isMatch)
    .sort((a, b) => getScore(a) - getScore(b) || 0);

  const toggle = (model) => {
    if (disabled || !isActive(model)) return;
    if (isSelected(model)) {
      setSelectedModels(selectedModels.filter((m) => m !== model));
    } else if (allowMultiple) {
      setSelectedModels([...selectedModels, model]);
    } else {
      setSelectedModels([model]);
    }
  };

  // "Select all" adds every model with a forecast, or only the matches
  // while searching or filtering
  const toAdd = models.filter(
    (model) => isMatch(model) && isActive(model) && !isSelected(model),
  );
  const topModels = models
    .filter((model) => scores.has(model) && isMatch(model) && isActive(model))
    .sort((a, b) => getScore(a) - getScore(b))
    .slice(0, Number(topCount) || 0);
  const handleSelectAll = () =>
    setSelectedModels([...selectedModels, ...toAdd]);
  // An empty selection falls back to the dataset's default model
  const handleReset = () => setSelectedModels([]);

  const handleSearchKeyDown = (event) => {
    if (event.key === "Enter") {
      const first = visibleModels.find(
        (model) => isActive(model) && !isSelected(model),
      );
      if (first) toggle(first);
    } else if (event.key === "Escape") {
      setSearch("");
    }
  };

  if (!models.length) {
    return (
      <Text c="dimmed" fs="italic" size="sm">
        No models available
      </Text>
    );
  }

  return (
    <Stack gap="sm" mt="md" className="respilens-model-selector">
      {/* One row: count, filter, scope, then the bulk actions beside them */}
      <Group gap="sm" wrap="wrap">
        <AddPickerButton
          aria-expanded={expanded}
          onClick={() => setExpanded((open) => !open)}
        >
          {title}
        </AddPickerButton>
        <Text span c="dimmed" size="sm">
          {selectedModels.length} of {models.length}
        </Text>
        {expanded && (
          <>
            <Tooltip
              label={
                <ShortcutHint
                  label="Filter models"
                  shortcut={shortcutKey === "M" ? "⇧M" : shortcutKey}
                />
              }
              disabled={!shortcutKey}
              openDelay={400}
            >
              <TextInput
                ref={searchRef}
                w={240}
                size="xs"
                placeholder="Filter models…"
                value={search}
                onChange={(event) => setSearch(event.currentTarget.value)}
                onKeyDown={handleSearchKeyDown}
                leftSection={<IconSearch size={14} />}
                rightSection={
                  search && (
                    <CloseButton
                      size="sm"
                      onClick={() => setSearch("")}
                      aria-label="Clear search"
                    />
                  )
                }
                aria-label="Filter forecasting models"
                aria-keyshortcuts={
                  shortcutKey ? shortcutKey.toUpperCase() : undefined
                }
                disabled={disabled}
              />
            </Tooltip>
            <SegmentedControl
              size="xs"
              value={query ? "all" : scope}
              onChange={setScope}
              data={[
                { value: "selected", label: "Selected" },
                { value: "all", label: "All" },
              ]}
              disabled={disabled || Boolean(query)}
              aria-label="Which models to list"
            />

            {allowMultiple && (
              <Group gap="md" ml="xs">
                <Tooltip
                  label={
                    isFiltered
                      ? `Add the ${toAdd.length} matching models`
                      : "Add every model with a forecast"
                  }
                  openDelay={300}
                >
                  <Anchor
                    component="button"
                    size="sm"
                    onClick={handleSelectAll}
                    disabled={disabled || toAdd.length === 0}
                  >
                    Select all
                  </Anchor>
                </Tooltip>
                <Tooltip label="Back to the default model" openDelay={300}>
                  <Anchor
                    component="button"
                    size="sm"
                    c="dimmed"
                    onClick={handleReset}
                    disabled={disabled || selectedModels.length === 0}
                  >
                    Reset
                  </Anchor>
                </Tooltip>
              </Group>
            )}
          </>
        )}
      </Group>

      {expanded && (modelInfo || hasScores) && (
        <Group gap="sm" wrap="wrap">
          {modelInfo && (
            <>
              <Select
                size="xs"
                w={170}
                data={KIND_OPTIONS}
                value={kind}
                onChange={(value) => setOption("kind", value)}
                allowDeselect={false}
                aria-label="Filter ensembles"
              />
              <Select
                size="xs"
                w={195}
                data={HUB_OPTIONS}
                value={hub}
                onChange={(value) => setOption("hub", value)}
                allowDeselect={false}
                aria-label="Filter by use in the hub's ensemble"
              />
            </>
          )}
          {hasScores && (
            <Select
              size="xs"
              w={180}
              data={[
                { value: "", label: "Sort by name" },
                ...metrics.map((key) => ({
                  value: key,
                  label: `Sort by ${METRICS[key].label}`,
                })),
              ]}
              value={metric || ""}
              onChange={(value) => setOption("metric", value)}
              allowDeselect={false}
              aria-label="Sort models, and show the score"
            />
          )}
          {hasScores && metric && (
            <>
              {!scoreRows && (
                <Select
                  size="xs"
                  w={140}
                  data={PERIOD_OPTIONS}
                  value={options.period || "season"}
                  onChange={(value) => setOption("period", value)}
                  allowDeselect={false}
                  aria-label="Forecast dates scored"
                />
              )}
              {!scoreRows && (
                <Select
                  size="xs"
                  w={185}
                  data={MIN_SUBMITTED_OPTIONS}
                  value={options.minSubmitted}
                  onChange={(value) => setOption("minSubmitted", value)}
                  allowDeselect={false}
                  aria-label="Only score models that submitted enough forecasts"
                />
              )}
              {allowMultiple && (
                <Group gap={6} wrap="nowrap">
                  <Tooltip
                    label="Plot only the best models listed that have a forecast"
                    openDelay={300}
                  >
                    <Anchor
                      component="button"
                      size="sm"
                      onClick={() => setSelectedModels(topModels)}
                      disabled={disabled || !topModels.length}
                    >
                      Select top
                    </Anchor>
                  </Tooltip>
                  <NumberInput
                    size="xs"
                    w={56}
                    min={1}
                    max={50}
                    allowDecimal={false}
                    value={topCount}
                    onChange={setTopCount}
                    aria-label="How many top models to select"
                  />
                </Group>
              )}
            </>
          )}
        </Group>
      )}

      {expanded && (
        <>
          {visibleModels.length === 0 ? (
            <Text size="sm" c="dimmed">
              {query
                ? `No model matches “${search.trim()}”.`
                : isFiltered
                  ? "No model matches these filters."
                  : "No models selected. Search above or switch to All."}
            </Text>
          ) : (
            <div
              style={{
                // Ordered down each column, then across
                columnWidth: 220,
                columnGap: "var(--mantine-spacing-md)",
              }}
            >
              {visibleModels.map((model) => {
                const active = isActive(model);
                const checked = isSelected(model);
                // Colour only once plotted: unselected models have no line yet
                const color = checked ? colorFor(model) : undefined;
                const checkbox = (
                  <Checkbox
                    size="xs"
                    radius="sm"
                    checked={checked}
                    onChange={() => toggle(model)}
                    disabled={disabled || !active}
                    color={color}
                    styles={{
                      root: { padding: "3px 0", minWidth: 0 },
                      body: { alignItems: "center" },
                      labelWrapper: { minWidth: 0 },
                      label: {
                        fontSize: 13,
                        fontWeight: checked ? 500 : 400,
                        whiteSpace: "nowrap",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        cursor: active ? "pointer" : "not-allowed",
                        ...(!isEnsembleEligible(modelInfo?.[model], target) && {
                          color: "var(--mantine-color-dimmed)",
                          fontStyle: "italic",
                        }),
                      },
                    }}
                    label={
                      <span
                        style={{
                          display: "inline-flex",
                          alignItems: "center",
                          maxWidth: "100%",
                        }}
                      >
                        <span
                          style={{
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                          }}
                        >
                          {modelTags?.has(model) ? (
                            <>
                              {model}
                              <Text
                                component="sup"
                                span
                                c="dimmed"
                                fz={9}
                                fw={600}
                                ml={2}
                                title={modelTags.get(model).title}
                              >
                                {modelTags.get(model).label}
                              </Text>
                            </>
                          ) : (
                            model
                          )}
                        </span>
                        {pendingModels?.has(model) && (
                          <PendingBadge pending={pendingModels.get(model)} />
                        )}
                      </span>
                    }
                    title={active ? model : undefined}
                  />
                );
                const info = (
                  <ModelInfo
                    model={model}
                    info={modelInfo?.[model]}
                    target={target}
                  />
                );
                const score = scores.get(model);
                const scoreText = hasScores && metric && (
                  <Text
                    span
                    size="xs"
                    c={score ? undefined : "dimmed"}
                    ml="auto"
                    px={6}
                    style={{
                      fontVariantNumeric: "tabular-nums",
                      borderRadius: 3,
                      background:
                        score &&
                        tint(versusBaseline(score[METRICS[metric].ratio])),
                    }}
                    title={
                      score &&
                      `${METRICS[metric].label}; submitted ${score.submittedPercent.toFixed(0)}% of forecasts`
                    }
                  >
                    {score ? score[metric].toPrecision(3) : "–"}
                  </Text>
                );
                const row = {
                  display: "flex",
                  alignItems: "center",
                  gap: 4,
                  minWidth: 0,
                  marginBottom: 2,
                  breakInside: "avoid",
                };
                if (active)
                  return (
                    <div key={model} style={row}>
                      {checkbox}
                      {info}
                      {scoreText}
                    </div>
                  );
                // Disabled inputs swallow hover events, so the tooltip sits on
                // a wrapper
                return (
                  <div key={model} style={row}>
                    <Tooltip
                      label={
                        selectedDates.length > 1
                          ? "Not available for these dates"
                          : "Not available for this date"
                      }
                      openDelay={200}
                    >
                      <div style={{ minWidth: 0, opacity: 0.55 }}>
                        {checkbox}
                      </div>
                    </Tooltip>
                    {info}
                    {scoreText}
                  </div>
                );
              })}
            </div>
          )}
          {visibleModels.some((model) => pendingModels?.has(model)) && (
            <Text size="xs" c="dimmed">
              <Badge
                component="span"
                size="xs"
                radius="sm"
                color="orange"
                variant="light"
                mr={4}
                style={{ textTransform: "none", verticalAlign: "baseline" }}
              >
                PR
              </Badge>
              indicates an open pull request to the hub. It isn&apos;t merged
              yet and should be considered with caution.
            </Text>
          )}
          {hasScores && metric && !scoreRows && (
            <Text size="xs" c="dimmed">
              {pageScores.error
                ? "The scores could not be loaded."
                : !pageScores.rows
                  ? "Loading scores…"
                  : !pageScores.scoredDates.length
                    ? "None of the selected dates can be scored yet: no week they forecast has been reported."
                    : `${METRICS[metric].label}: ${pageScores.season.replace("-20", "–")} season${SCORED_DATES_NOTE[options.period]?.(pageScores.scoredDates.length, selectedDates.length) ?? ""}, ${pageScores.places}, ${pageScores.horizons}. Lower is better: green beats ${pageScores.baseline}, magenta does worse; – if a model has no score.`}
            </Text>
          )}
          {modelInfo && <ModelInfoNote />}
          {hasDashedLine && (
            <Text size="xs" c="dimmed">
              Dashed lines: models left out of the hub&apos;s ensemble.
            </Text>
          )}
        </>
      )}
    </Stack>
  );
};

export default ModelSelector;
