import { useRef, useState } from "react";
import {
  Group,
  Stack,
  Text,
  TextInput,
  SegmentedControl,
  Anchor,
  Checkbox,
  CloseButton,
  Tooltip,
  Badge,
  UnstyledButton,
} from "@mantine/core";
import {
  IconChevronDown,
  IconChevronRight,
  IconSearch,
} from "@tabler/icons-react";
import { getModelColor, getModelStyle } from "../config/datasets";
import { useKeyboardShortcut } from "../hooks/useKeyboardShortcut";
import ShortcutHint from "./ShortcutHint";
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
  title = "Models",
}) => {
  const [expanded, setExpanded] = useState(true);
  const [scope, setScope] = useState("all");
  const [search, setSearch] = useState("");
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
  const visibleModels = query
    ? pool.filter((model) => model.toLowerCase().includes(query))
    : pool;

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
  // while searching
  const toAdd = (query ? visibleModels : models).filter(
    (model) => isActive(model) && !isSelected(model),
  );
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

  const Chevron = expanded ? IconChevronDown : IconChevronRight;
  return (
    <Stack
      gap="sm"
      mt="md"
      pt="md"
      style={{ borderTop: "1px solid var(--respilens-hairline)" }}
    >
      {/* One row: count, filter, scope, then the bulk actions beside them */}
      <Group gap="sm" wrap="wrap">
        <UnstyledButton
          aria-expanded={expanded}
          onClick={() => setExpanded((open) => !open)}
        >
          <Group component="span" gap={5} wrap="nowrap">
            <Chevron size={16} aria-hidden="true" />
            <Text span fw={600} size="sm">
              {title}{" "}
              <Text span c="dimmed" size="sm" fw={400}>
                {selectedModels.length} of {models.length}
              </Text>
            </Text>
          </Group>
        </UnstyledButton>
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
                    query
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

      {expanded && (
        <>
          {visibleModels.length === 0 ? (
            <Text size="sm" c="dimmed">
              {query
                ? `No model matches “${search.trim()}”.`
                : "No models selected. Search above or switch to All."}
            </Text>
          ) : (
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
                columnGap: "var(--mantine-spacing-md)",
                rowGap: 2,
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
                if (active) return <div key={model}>{checkbox}</div>;
                // Disabled inputs swallow hover events, so the tooltip sits on
                // a wrapper
                return (
                  <Tooltip
                    key={model}
                    label={
                      selectedDates.length > 1
                        ? "Not available for these dates"
                        : "Not available for this date"
                    }
                    openDelay={200}
                  >
                    <div>{checkbox}</div>
                  </Tooltip>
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
