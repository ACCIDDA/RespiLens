import {
  Anchor,
  Badge,
  Group,
  HoverCard,
  Stack,
  Text,
  Tooltip,
  UnstyledButton,
} from "@mantine/core";
import { IconInfoCircle, IconStack2 } from "@tabler/icons-react";
import { isEnsembleEligible, isOfficialEnsemble } from "../utils/modelInfo";

const isLink = (url) => /^https?:\/\//.test(url || "");

const ensembleLabel = (model, info) =>
  isOfficialEnsemble(model)
    ? "Hub ensemble"
    : info.hub_ensemble
      ? "Ensemble of hub models"
      : "Ensemble model";

// Beside a model's name: marks ensembles, and opens what the model's team
// says about it. Renders nothing for models without metadata.
const ModelInfo = ({ model, info, target = null }) => {
  if (!info) return null;
  const isEnsemble = info.ensemble || info.hub_ensemble;

  return (
    <Group component="span" gap={3} wrap="nowrap" style={{ flexShrink: 0 }}>
      {isEnsemble && (
        <Tooltip label={ensembleLabel(model, info)} openDelay={200}>
          <IconStack2
            size={14}
            color={
              isOfficialEnsemble(model)
                ? "var(--mantine-primary-color-filled)"
                : "var(--mantine-color-dimmed)"
            }
            role="img"
            aria-label={ensembleLabel(model, info)}
          />
        </Tooltip>
      )}
      <HoverCard width={340} shadow="md" openDelay={150} withinPortal>
        <HoverCard.Target>
          <UnstyledButton
            aria-label={`About ${model}`}
            style={{ display: "inline-flex", padding: 2 }}
          >
            <IconInfoCircle size={13} color="var(--mantine-color-dimmed)" />
          </UnstyledButton>
        </HoverCard.Target>
        <HoverCard.Dropdown>
          <Stack gap={6} fz="xs" style={{ whiteSpace: "normal" }}>
            <div>
              <Text size="sm" fw={600}>
                {info.name || model}
              </Text>
              <Text size="xs" c="dimmed">
                {info.team}
              </Text>
            </div>
            <Group gap={4}>
              {!isOfficialEnsemble(model) && (
                <Badge
                  size="xs"
                  variant="light"
                  color={
                    isEnsembleEligible(model, info, target) ? "green" : "gray"
                  }
                  tt="none"
                >
                  {isEnsembleEligible(model, info, target)
                    ? "Eligible for the hub ensemble"
                    : `Not in the hub ensemble${info.designated ? " for this target" : ""}`}
                </Badge>
              )}
              {isEnsemble && (
                <Badge size="xs" variant="light" tt="none">
                  {ensembleLabel(model, info)}
                </Badge>
              )}
            </Group>
            {info.methods && (
              <Text size="xs" lineClamp={8}>
                <b>Methods:</b> {info.methods}
              </Text>
            )}
            {info.data && (
              <Text size="xs" lineClamp={5}>
                <b>Data:</b> {info.data}
              </Text>
            )}
            <Group gap="sm">
              {[
                ["Website", info.website],
                ["Code", info.code],
              ]
                .filter(([, url]) => isLink(url))
                .map(([label, url]) => (
                  <Anchor
                    key={label}
                    href={url}
                    target="_blank"
                    rel="noopener noreferrer"
                    size="xs"
                  >
                    {label}
                  </Anchor>
                ))}
            </Group>
          </Stack>
        </HoverCard.Dropdown>
      </HoverCard>
    </Group>
  );
};

// What the grey names and the icon mean, under a list of models
export const ModelInfoNote = () => (
  <Text size="xs" c="dimmed">
    <i>Italics</i>: not included in the hub ensemble.{" "}
    <IconStack2 size={13} style={{ verticalAlign: "text-bottom" }} /> Ensemble
    model (blue: hub ensemble).
  </Text>
);

export default ModelInfo;
