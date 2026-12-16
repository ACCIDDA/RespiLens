import { Group, Text } from "@mantine/core";
import { SCORE_COLORS } from "../utils/evaluation";

/** The scores' color scale: "Best" to "Worst", with their values if given. */
const GradientBar = ({ best = null, worst = null }) => (
  <Group gap={6} wrap="nowrap">
    <Text size="xs">Best{best && ` ${best}`}</Text>
    <div
      style={{
        width: 110,
        height: 10,
        borderRadius: 2,
        background: `linear-gradient(to right, ${SCORE_COLORS.join(", ")})`,
      }}
    />
    <Text size="xs">Worst{worst && ` ${worst}`}</Text>
  </Group>
);

export default GradientBar;
