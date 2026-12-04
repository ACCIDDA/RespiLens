import { Anchor, Group, Text } from "@mantine/core";
import { ACCIDDA, INSIGHT_NET } from "../config/branding";

// Site footer, under every page but About (which carries the full funding
// acknowledgment, FundingAcknowledgment): "Built by [ACCIDDA], a member of
// [Insight Net]". Each half stays on one line; on a phone they stack.
const LOGO_HEIGHT = 20;

const PartnerLogo = ({ href, src, alt, label }) => (
  <Anchor
    href={href}
    target="_blank"
    rel="noopener noreferrer"
    aria-label={label}
    title={label}
    className="respilens-partner-logo"
  >
    <img
      src={src}
      alt={alt}
      style={{ height: LOGO_HEIGHT, width: "auto", display: "block" }}
    />
  </Anchor>
);

const SiteFooter = () => (
  <Group
    component="footer"
    justify="center"
    align="center"
    gap="md"
    py="md"
    px="md"
    style={{
      borderTop: "1px solid var(--mantine-color-default-border)",
      background: "var(--mantine-color-gray-0)",
    }}
  >
    <Group gap="xs" wrap="nowrap" align="center">
      <Text size="xs" c="dimmed">
        Built by
      </Text>
      <Group gap={2} wrap="nowrap" align="flex-end">
        <PartnerLogo
          href={ACCIDDA.url}
          src={ACCIDDA.logo}
          alt={ACCIDDA.name}
          label={`${ACCIDDA.name}, the ${ACCIDDA.fullName}`}
        />
        <Text size="xs" c="dimmed" lh={1}>
          ,
        </Text>
      </Group>
    </Group>
    <Group gap="xs" wrap="nowrap" align="center">
      <Text size="xs" c="dimmed">
        a member of
      </Text>
      <PartnerLogo
        href={INSIGHT_NET.url}
        src={INSIGHT_NET.wordmark}
        alt={INSIGHT_NET.name}
        label={`${INSIGHT_NET.name}, CDC's ${INSIGHT_NET.fullName}`}
      />
    </Group>
  </Group>
);

export default SiteFooter;
