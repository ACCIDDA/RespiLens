import { useMemo } from "react";
import { useNavigate } from "react-router-dom";
import {
  Badge,
  Button,
  Container,
  Group,
  Paper,
  Select,
  Stack,
  Text,
  Title,
} from "@mantine/core";
import Seo from "../Seo";
import NSSPGeoMap from "../NSSPGeoMap";
import { useAsyncData } from "../../hooks/useAsyncData";
import { fetchJson, getDataPath } from "../../utils/paths";
import { fetchNsspStatesGeoJson } from "../../utils/nsspGeo";
import {
  NSSP_MAP_COLORS,
  NSSP_MAP_HEIGHTS,
  getNsspUsFeatureCallout,
} from "../../utils/nsspMap";
import { STATE_OPTIONS, SUMMARY_STATES } from "./summaryStates";

// States with MetroCast forecasts also get health-district charts
const DISTRICT_COLOR = "#5f8fda";
const STATE_COLOR = NSSP_MAP_COLORS.base;

const Swatch = ({ color, label }) => (
  <Group gap={6} wrap="nowrap">
    <div
      style={{
        width: 14,
        height: 14,
        background: color,
        border: `1px solid ${NSSP_MAP_COLORS.outline}`,
        borderRadius: 2,
      }}
    />
    <Text size="xs" c="dimmed">
      {label}
    </Text>
  </Group>
);

// /summary: pick a state on the map (or in the list) to open its summary
const StateSummaryIndex = () => {
  const navigate = useNavigate();
  const { data } = useAsyncData(async () => {
    const [states, meta] = await Promise.all([
      fetchNsspStatesGeoJson(),
      fetchJson(getDataPath("flumetrocast/metadata.json")).catch(() => null),
    ]);
    return { states, meta };
  }, []);

  // MetroCast's statewide locations, by state name
  const withDistricts = useMemo(
    () =>
      new Set(
        (data?.meta?.locations || [])
          .filter((l) => !l.location_name.includes(", "))
          .map((l) => l.location_name),
      ),
    [data],
  );
  const hasDistricts = (code) => withDistricts.has(SUMMARY_STATES[code]?.name);
  const open = (code) => code && navigate(`/summary/${code}`);

  return (
    <>
      <Seo
        title="RespiLens | State Summaries"
        description="Flu, COVID-19 and RSV forecast summaries for every state: ED visits, hospital admissions, peak and health-district forecasts."
        canonicalPath="/summary"
      />
      <Container size="xl" pt="md" pb="xl">
        <Stack gap="lg">
          <Group justify="space-between" align="flex-end" wrap="wrap">
            <div>
              <Group gap="xs">
                <Title order={1}>State Summaries</Title>
                <Badge variant="filled" color="red">
                  Beta
                </Badge>
              </Group>
              <Text c="dimmed">
                Ensemble forecasts of flu, COVID-19 and RSV for one state on one
                page. Pick a state on the map or in the list.
              </Text>
            </div>
            <Select
              aria-label="State"
              placeholder="Choose a state"
              w={240}
              searchable
              data={STATE_OPTIONS}
              onChange={open}
            />
          </Group>
          <Paper withBorder radius="md" p="md">
            <Stack gap="xs">
              {data?.states && (
                <NSSPGeoMap
                  featureCollection={data.states}
                  height={NSSP_MAP_HEIGHTS.usa}
                  projectionKind="usa"
                  getFeatureKey={(f) => f.properties.GEOID}
                  getFeatureLabel={(f) =>
                    `${f.properties.NAME}${hasDistricts(f.properties.STUSAB) ? " (with health districts)" : ""}`
                  }
                  getFeatureFill={(f) =>
                    hasDistricts(f.properties.STUSAB)
                      ? DISTRICT_COLOR
                      : STATE_COLOR
                  }
                  isFeatureClickable={(f) =>
                    Boolean(SUMMARY_STATES[f.properties.STUSAB])
                  }
                  onFeatureClick={(f) => open(f.properties.STUSAB)}
                  getFeatureCallout={getNsspUsFeatureCallout}
                />
              )}
              <Group justify="space-between" wrap="wrap">
                <Group gap="md">
                  <Swatch color={STATE_COLOR} label="Statewide forecasts" />
                  <Swatch
                    color={DISTRICT_COLOR}
                    label="Also health districts (MetroCast)"
                  />
                </Group>
                {/* Not on the map's projection */}
                <Button variant="default" size="xs" onClick={() => open("PR")}>
                  Puerto Rico
                </Button>
              </Group>
            </Stack>
          </Paper>
        </Stack>
      </Container>
    </>
  );
};

export default StateSummaryIndex;
