import { useState } from "react";
import {
  Badge,
  Box,
  Checkbox,
  Group,
  Loader,
  Pill,
  SimpleGrid,
  Select,
  Stack,
  Switch,
  Text,
  TextInput,
} from "@mantine/core";
import { IconSearch } from "@tabler/icons-react";
import { useSurveillancePicker } from "../hooks/useSurveillanceOverlays";
import { groupSurveillanceMeasures } from "../utils/surveillanceOverlays";
import AddPickerButton from "./AddPickerButton";

const pathogens = [
  { value: "flu", label: "Flu" },
  { value: "rsv", label: "RSV" },
  { value: "covid", label: "COVID-19" },
  { value: "combined", label: "All pathogens" },
];
const selectProps = {
  size: "xs",
  allowDeselect: false,
  maxDropdownHeight: 190,
};

export default function SurveillanceOverlayPicker({
  overlay,
  defaultPathogen,
}) {
  const { expanded, setExpanded } = overlay;
  const picker = useSurveillancePicker(overlay, expanded);
  const [search, setSearch] = useState("");
  const [pathogen, setPathogen] = useState(defaultPathogen);
  if (!overlay.available) return null;

  const query = search.trim().toLowerCase();
  const groups = groupSurveillanceMeasures(picker.options, pathogen, query);
  const { shares } = picker;
  const selected = new Set(overlay.selected.map(({ id }) => id));

  return (
    <Stack gap="sm" mt="md" className="respilens-surveillance-picker">
      <Group gap="xs">
        <Group gap={6} wrap="nowrap">
          <AddPickerButton
            aria-expanded={expanded}
            onClick={() => setExpanded((open) => !open)}
          >
            Add surveillance
          </AddPickerButton>
          <Badge size="sm" variant="filled" color="red">
            Beta
          </Badge>
        </Group>
        {overlay.selected.map(
          ({ id, source, label, color, geography, location }) => (
            <Pill
              maw="100%"
              key={id}
              withRemoveButton
              onRemove={() => overlay.toggle(id)}
              removeButtonProps={{
                "aria-label": `Remove ${geography} ${source} ${label}`,
                "aria-hidden": false,
                tabIndex: 0,
              }}
              title={`${source} · ${label} · ${geography}`}
            >
              <Group component="span" gap={5} wrap="nowrap">
                <Box
                  component="span"
                  w={7}
                  h={7}
                  bg={color}
                  style={{ borderRadius: "50%", flexShrink: 0 }}
                />
                <Text span inherit truncate>
                  {location.replace("_", " HSA ")} · {source} · {label}
                </Text>
              </Group>
            </Pill>
          ),
        )}

        {overlay.loading && (
          <Loader size="xs" aria-label="Loading selected surveillance" />
        )}
      </Group>
      {overlay.failed && (
        <Text size="xs" c="red" role="status">
          Some selected surveillance data could not be loaded.
        </Text>
      )}
      {expanded && (
        <>
          <Switch
            size="sm"
            label="Divide by mean"
            checked={overlay.divideByMean}
            onChange={(event) =>
              overlay.setDivideByMean(event.currentTarget.checked)
            }
          />
          <SimpleGrid
            cols={{ base: 1, sm: 2, md: 4 }}
            spacing="sm"
            verticalSpacing="xs"
          >
            <Select
              {...selectProps}
              label="Location"
              searchable
              data={picker.locations}
              value={picker.location}
              onChange={picker.setLocation}
              nothingFoundMessage="No matching locations"
              onClick={(event) => event.currentTarget.select()}
            />

            <Select
              {...selectProps}
              label="Pathogen"
              data={pathogens}
              value={pathogen}
              onChange={setPathogen}
            />
            <Select
              {...selectProps}
              label="Source"
              data={[
                {
                  value: "NHSN",
                  label: "NHSN",
                  disabled: picker.location.includes("_"),
                },
                { value: "NSSP", label: "NSSP", disabled: !shares },
              ]}
              value={picker.source}
              onChange={picker.setSource}
            />

            <TextInput
              size="xs"
              label="Measure"
              aria-label="Search surveillance series"
              placeholder="Search surveillance series"
              leftSection={<IconSearch size={14} />}
              value={search}
              onChange={(event) => setSearch(event.currentTarget.value)}
            />
          </SimpleGrid>
          {picker.loading ? (
            <Loader size="xs" aria-label="Loading surveillance" />
          ) : (
            <>
              {picker.failed && (
                <Text size="xs" c="red" role="status">
                  Some surveillance data could not be loaded.
                </Text>
              )}
              {groups.length ? (
                <Stack gap="md">
                  {groups.map(({ title, items }) => (
                    <Stack key={title} role="group" aria-label={title} gap={6}>
                      <Text size="sm" fw={600}>
                        {title}
                      </Text>
                      <SimpleGrid
                        cols={{ base: 1, sm: 2, lg: 3 }}
                        spacing="md"
                        verticalSpacing={6}
                      >
                        {items.map(({ id, label }) => (
                          <Checkbox
                            key={id}
                            size="xs"
                            label={label}
                            checked={selected.has(id)}
                            onChange={() => overlay.toggle(id)}
                          />
                        ))}
                      </SimpleGrid>
                    </Stack>
                  ))}
                </Stack>
              ) : (
                <Text size="xs" c="dimmed">
                  {pathogen === "combined" && !query
                    ? `No measures for all pathogens are available from ${picker.source} for this plot.`
                    : "No matching surveillance series."}
                </Text>
              )}
            </>
          )}
        </>
      )}
    </Stack>
  );
}
