import { Fragment } from "react";
import { Anchor, Group, Image, Paper, Stack, Text } from "@mantine/core";
import {
  ACCIDDA,
  CDC_DISCLAIMER,
  CFA,
  INSIGHT_NET,
  MAINTAINERS,
  MAINTAINERS_AFFILIATION,
} from "../config/branding";

const ExternalLink = (props) => (
  <Anchor target="_blank" rel="noopener noreferrer" {...props} />
);

// "Emily Przykucki and Joseph Lemaitre", linked where there is a page
const Maintainers = () =>
  MAINTAINERS.map(({ name, url }, i) => (
    <Fragment key={name}>
      {i > 0 && (i === MAINTAINERS.length - 1 ? " and " : ", ")}
      {url ? <ExternalLink href={url}>{name}</ExternalLink> : name}
    </Fragment>
  ));

// The About page's funding and team acknowledgment, with the Insight Net
// symbol beside it
const FundingAcknowledgment = () => (
  <Paper withBorder radius="md" p="md">
    <Group gap="md" align="center" wrap="nowrap">
      <ExternalLink href={INSIGHT_NET.url} style={{ flex: "0 0 auto" }}>
        <Image
          src={INSIGHT_NET.symbol}
          alt={INSIGHT_NET.name}
          w={80}
          h="auto"
        />
      </ExternalLink>
      <Stack gap={4} style={{ flex: 1, minWidth: 0 }}>
        <Text>
          RespiLens is an open-source project funded by the CDC’s{" "}
          <ExternalLink href={CFA.url}>{CFA.name}</ExternalLink>, through
          cooperative agreement {CFA.award}.
        </Text>
        <Text>
          It is built and maintained by{" "}
          <ExternalLink href={ACCIDDA.url}>{ACCIDDA.name}</ExternalLink>, the{" "}
          {ACCIDDA.fullName} and a member of CDC&apos;s{" "}
          <ExternalLink href={INSIGHT_NET.url}>{INSIGHT_NET.name}</ExternalLink>
          , particularly by <Maintainers /> ({MAINTAINERS_AFFILIATION}).
        </Text>
        <Text size="xs" c="dimmed">
          {CDC_DISCLAIMER}
        </Text>
      </Stack>
    </Group>
  </Paper>
);

export default FundingAcknowledgment;
