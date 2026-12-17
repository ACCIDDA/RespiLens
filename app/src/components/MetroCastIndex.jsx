import { Link, useNavigate } from "react-router-dom";
import {
  Anchor,
  Button,
  Container,
  Grid,
  Group,
  Paper,
  Stack,
  Table,
  Text,
  Title,
} from "@mantine/core";
import { IconChartBar } from "@tabler/icons-react";
import Seo from "./Seo";
import NSSPGeoMap from "./NSSPGeoMap";
import {
  EvaluationAnnouncement,
  MetroCastStartAnnouncement,
  StateSummaryAnnouncement,
} from "./FrontPage";
import ChristmasLights from "./layout/ChristmasLights";
import { useAsyncData } from "../hooks/useAsyncData";
import { fetchJson, getDataPath } from "../utils/paths";
import {
  buildForecastPath,
  setEvaluationInPathname,
} from "../utils/forecastRoutes";
import {
  NSSP_STATE_NAME_TO_INFO,
  fetchNsspStatesGeoJson,
} from "../utils/nsspGeo";
import { NSSP_MAP_COLORS, NSSP_MAP_HEIGHTS } from "../utils/nsspMap";

const TARGETS = {
  ed: { label: "ED visits due to flu", color: "#8fb3e8" },
  hosp: { label: "Flu hospital admissions", color: "#f2b880" },
};

const HUB_PATH = buildForecastPath("metrocast_forecasts", null);
const getPath = (id) => buildForecastPath("metrocast_forecasts", id);
const getEvaluationPath = (path) => setEvaluationInPathname(path, true);

// The places scored on admissions; the others have ED visits
const fetchAdmissionsPlaces = async () => {
  const index = await fetchJson(getDataPath("flumetrocast/evaluation.json"));
  const name = Object.values(index["Flu hosp admits"]?.["4wk"] || {})[0];
  if (!name) return [];
  return (await fetchJson(getDataPath(`flumetrocast/${name}.json`))).locations;
};

const fetchStates = async () => {
  const [geo, metadata, admissions] = await Promise.all([
    fetchNsspStatesGeoJson(),
    fetchJson(getDataPath("flumetrocast/metadata.json")),
    fetchAdmissionsPlaces().catch(() => []),
  ]);
  const names = metadata.locations.map((entry) => entry.location_name);
  const states = metadata.locations
    .filter((entry) => NSSP_STATE_NAME_TO_INFO[entry.location_name])
    .map(({ abbreviation: id, location_name: name }) => {
      const code = NSSP_STATE_NAME_TO_INFO[name].abbreviation;
      return {
        code,
        name,
        path: getPath(id),
        target: admissions.includes(id) ? "hosp" : "ed",
        places: names.filter((place) => place.endsWith(`, ${code}`)).length,
      };
    })
    .sort((a, b) => a.name.localeCompare(b.name));
  return { geo, states };
};

const Swatch = ({ color, children }) => (
  <Group gap={6} wrap="nowrap">
    <div
      style={{
        flexShrink: 0,
        width: 14,
        height: 14,
        background: color,
        border: `1px solid ${NSSP_MAP_COLORS.outline}`,
        borderRadius: 2,
      }}
    />
    {children}
  </Group>
);

const LegendLabel = ({ children }) => (
  <Text size="xs" c="dimmed">
    {children}
  </Text>
);

const countPlaces = (count) =>
  `${count} local ${count === 1 ? "area" : "areas"}`;

// /forecasts/flu-metrocast: pick a state on the map or in the list, or go to
// the evaluation of every place
const MetroCastIndex = () => {
  const navigate = useNavigate();
  const { data, error } = useAsyncData(fetchStates, []);
  const states = data?.states || [];
  const getState = (feature) =>
    states.find(({ code }) => code === feature.properties.STUSAB);

  return (
    <>
      <Seo
        title="RespiLens | Flu MetroCast Forecasts"
        description="Local influenza forecasts from the Flu MetroCast Hub: pick a state to see its forecasts for cities and health districts, or compare how the models performed."
        canonicalPath={HUB_PATH}
      />
      <StateSummaryAnnouncement />
      <EvaluationAnnouncement />
      <MetroCastStartAnnouncement />
      <ChristmasLights />
      <Container size="xl" pt="md" pb="xl">
        <Stack gap="lg">
          <Group justify="space-between" align="flex-end" wrap="wrap">
            <div>
              <Title order={1}>Flu MetroCast</Title>
              <Text c="dimmed">
                Flu forecasts for cities and local areas. Pick a state to see
                its forecasts.
              </Text>
            </div>
            <Button
              component={Link}
              to={getEvaluationPath(HUB_PATH)}
              variant="light"
              leftSection={<IconChartBar size={16} />}
            >
              Evaluate models in all places
            </Button>
          </Group>
          {error && (
            <Text size="sm" c="red">
              Unable to load the MetroCast locations.
            </Text>
          )}
          {data && (
            <Grid gutter="lg">
              <Grid.Col span={{ base: 12, md: 8 }} order={{ md: 2 }}>
                <Paper withBorder radius="md" p="md">
                  <Stack gap="xs">
                    <NSSPGeoMap
                      featureCollection={data.geo}
                      height={NSSP_MAP_HEIGHTS.usa}
                      projectionKind="usa"
                      glowOnHover
                      getFeatureKey={(f) => f.properties.GEOID}
                      getFeatureLabel={(f) => {
                        const state = getState(f);
                        return state
                          ? `${state.name}: ${TARGETS[state.target].label}, ${countPlaces(state.places)}`
                          : `${f.properties.NAME}: not in MetroCast`;
                      }}
                      getFeatureFill={(f) =>
                        TARGETS[getState(f)?.target]?.color ||
                        NSSP_MAP_COLORS.fallback
                      }
                      isFeatureClickable={(f) => Boolean(getState(f))}
                      getFeatureUrl={(f) => getState(f)?.path}
                      onFeatureClick={(f) => navigate(getState(f).path)}
                    />
                    <Group gap="md">
                      {Object.values(TARGETS).map(({ label, color }) => (
                        <Swatch key={label} color={color}>
                          <LegendLabel>{label}</LegendLabel>
                        </Swatch>
                      ))}
                      <Swatch color={NSSP_MAP_COLORS.fallback}>
                        <LegendLabel>Not in MetroCast</LegendLabel>
                      </Swatch>
                    </Group>
                  </Stack>
                </Paper>
              </Grid.Col>
              <Grid.Col span={{ base: 12, md: 4 }} order={{ base: 2, md: 1 }}>
                <Table verticalSpacing={5} horizontalSpacing="xs">
                  <Table.Tbody>
                    {states.map(({ code, name, path, target, places }) => (
                      <Table.Tr key={code}>
                        <Table.Td>
                          <Swatch color={TARGETS[target].color}>
                            <Anchor
                              component={Link}
                              to={path}
                              size="sm"
                              fw={600}
                            >
                              {name}
                            </Anchor>
                          </Swatch>
                        </Table.Td>
                        <Table.Td c="dimmed" fz="xs">
                          {countPlaces(places)}
                        </Table.Td>
                        <Table.Td ta="right">
                          <Anchor
                            component={Link}
                            to={getEvaluationPath(path)}
                            size="xs"
                            aria-label={`Evaluation in ${name}`}
                          >
                            Evaluation
                          </Anchor>
                        </Table.Td>
                      </Table.Tr>
                    ))}
                  </Table.Tbody>
                </Table>
              </Grid.Col>
            </Grid>
          )}
        </Stack>
      </Container>
    </>
  );
};

export default MetroCastIndex;
