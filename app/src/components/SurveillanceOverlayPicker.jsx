import { useState } from "react";
import {
  Box,
  Checkbox,
  Group,
  Loader,
  Pill,
  Popover,
  ScrollArea,
  Stack,
  Text,
  TextInput,
  UnstyledButton,
} from "@mantine/core";
import { IconPlus, IconSearch } from "@tabler/icons-react";

export default function SurveillanceOverlayPicker({ overlay }) {
  const [search, setSearch] = useState("");
  if (!overlay.available) return null;

  const query = search.trim().toLowerCase();
  const matches = overlay.options.filter(({ label, source }) =>
    `${source} ${label}`.toLowerCase().includes(query),
  );
  const selected = new Set(overlay.selected.map(({ id }) => id));

  return (
    <Group gap="xs" fz="sm" mt="md">
      <Popover
        position="bottom-start"
        width="min(380px, calc(100vw - 48px))"
        shadow="md"
        trapFocus
        onOpen={overlay.activate}
        onClose={() => setSearch("")}
      >
        <Popover.Target>
          <UnstyledButton className="respilens-inline-picker">
            Add surveillance{" "}
            <IconPlus className="respilens-inline-picker-caret" />
          </UnstyledButton>
        </Popover.Target>
        <Popover.Dropdown>
          <Stack gap="xs">
            <Text size="sm" fw={600}>
              Surveillance in {overlay.geography}
            </Text>
            <TextInput
              size="xs"
              aria-label="Search surveillance series"
              placeholder="Search surveillance series"
              leftSection={<IconSearch size={14} />}
              value={search}
              onChange={(event) => setSearch(event.currentTarget.value)}
              data-autofocus
            />
            {overlay.loading ? (
              <Loader size="xs" aria-label="Loading surveillance" />
            ) : (
              <>
                {overlay.failed && (
                  <Text size="xs" c="red" role="status">
                    Some surveillance data could not be loaded.
                  </Text>
                )}
                {matches.length ? (
                  <ScrollArea.Autosize mah={280} type="auto">
                    <Stack gap="sm" pr="sm">
                      {["NHSN", "NSSP"].map((source) => {
                        const options = matches.filter(
                          (option) => option.source === source,
                        );
                        return options.length ? (
                          <Stack key={source} gap={6}>
                            <Text size="xs" fw={600}>
                              {source}
                            </Text>
                            {options.map(({ id, label }) => (
                              <Checkbox
                                key={id}
                                size="xs"
                                label={label}
                                checked={selected.has(id)}
                                onChange={() => overlay.toggle(id)}
                              />
                            ))}
                          </Stack>
                        ) : null;
                      })}
                    </Stack>
                  </ScrollArea.Autosize>
                ) : (
                  <Text size="xs" c="dimmed">
                    No matching surveillance series.
                  </Text>
                )}
              </>
            )}
          </Stack>
        </Popover.Dropdown>
      </Popover>
      {overlay.selected.map(({ id, source, label, color }) => (
        <Pill
          key={id}
          withRemoveButton
          onRemove={() => overlay.toggle(id)}
          removeButtonProps={{
            "aria-label": `Remove ${source} ${label}`,
            "aria-hidden": false,
            tabIndex: 0,
          }}
          title={`${source} · ${label} · ${overlay.geography}`}
        >
          <Group component="span" gap={5} wrap="nowrap">
            <Box
              component="span"
              w={7}
              h={7}
              bg={color}
              style={{ borderRadius: "50%", flexShrink: 0 }}
            />
            {source} · {label}
          </Group>
        </Pill>
      ))}
    </Group>
  );
}
