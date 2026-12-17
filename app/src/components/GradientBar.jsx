import { Group, Text } from "@mantine/core";
import { SCORE_COLORS } from "../utils/evaluation";

/** A color scale: by default the scores', "Best" to "Worst", with their values if given. */
const GradientBar = ({
  best = null,
  worst = null,
  labels = ["Best", "Worst"],
  colors = SCORE_COLORS,
}) => (
  <Group gap={6} wrap="nowrap">
    <Text size="xs">
      {labels[0]}
      {best && ` ${best}`}
    </Text>
    <div
      style={{
        width: 110,
        height: 10,
        borderRadius: 2,
        background: `linear-gradient(to right, ${colors.join(", ")})`,
      }}
    />
    <Text size="xs">
      {labels[1]}
      {worst && ` ${worst}`}
    </Text>
  </Group>
);

export default GradientBar;
