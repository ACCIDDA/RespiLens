import { INTERVAL_KEYS } from "../config/forecastIntervals";
import { useContext } from "react";
import { Link } from "react-router-dom";
import {
  Anchor,
  Group,
  Stack,
  Title,
  Text,
  Popover,
  Tooltip,
  ActionIcon,
  SegmentedControl,
  Switch,
} from "@mantine/core";
import {
  IconAdjustmentsHorizontal,
  IconShare,
  IconDownload,
  IconZoomReset,
} from "@tabler/icons-react";
import { useView } from "../hooks/useView";
import { useEvaluation } from "../hooks/useEvaluation";
import { buildForecastPath } from "../utils/forecastRoutes";
import { getDatasetTitleFromView } from "../utils/datasetUtils";
import LocationPicker, { MetroCityPicker } from "./LocationPicker";
import NsspCountyPicker from "./NsspCountyPicker";
import TargetSelector from "./TargetSelector";
import DateSelector from "./DateSelector";
import { ChartInfoButton } from "./KeyboardShortcutsModal";
import ShortcutHint from "./ShortcutHint";
import { useKeyboardShortcut } from "../hooks/useKeyboardShortcut";
import { nextIntervalVisibility } from "../utils/intervalCycle";
import { ChartAboutContext } from "../contexts/ChartAboutContext";
import ForecastChartControls from "./controls/ForecastChartControls";

// The chart's title doubles as its setup: "<target> in <location>", with the
// forecast date on the line below (source and freshness are captioned under
// the chart). Display options and
// actions on the view stay as quiet icons to the right.
const ChartHeader = ({ onShare, shareCopied, onDownload, onResetView }) => {
  const {
    viewType,
    currentDataset,
    loading,
    availableTargets,
    availableDates,
    selectedDates,
    setSelectedDates,
    activeDate,
    setActiveDate,
    chartScale,
    setChartScale,
    intervalVisibility,
    setIntervalVisibility,
    showLegend,
    setShowLegend,
    showNowcasts,
    setShowNowcasts,
    showSampleTrajectories,
    setShowSampleTrajectories,
    showOtherGroundTruthSeasons,
    setShowOtherGroundTruthSeasons,
    showHistogram,
    setShowHistogram,
    metrocastSpan,
    setMetrocastSpan,
    showLongTermQuantiles,
    setShowLongTermQuantiles,
    colorSeed,
    setColorSeed,
  } = useView();

  const about = useContext(ChartAboutContext);
  const isSurveillance = viewType === "nhsnall" || viewType === "nsspall";
  const { canEvaluate, isEvaluation, isEveryPlace, shown, setIsEvaluation } =
    useEvaluation();
  const hasChart = !isEvaluation || shown !== "table";
  useKeyboardShortcut("r", onResetView);
  useKeyboardShortcut("d", onDownload, hasChart);
  useKeyboardShortcut(
    "i",
    () =>
      setIntervalVisibility(
        nextIntervalVisibility(intervalVisibility, INTERVAL_KEYS),
      ),
    !isSurveillance,
  );
  const hasTargets = availableTargets?.length > 0;
  const datasetTitle =
    viewType === "flu_peak"
      ? "FluSight peak forecasts"
      : getDatasetTitleFromView(viewType) || currentDataset?.fullName;

  return (
    <Group justify="space-between" align="flex-start" wrap="nowrap" gap="md">
      <Stack gap={6} style={{ minWidth: 0 }}>
        <Title
          order={2}
          fz={{ base: 20, sm: 24 }}
          fw={600}
          lh={1.35}
          style={{ textWrap: "balance" }}
        >
          {hasTargets ? <TargetSelector /> : datasetTitle}{" "}
          <Text span inherit c="dimmed" fw={400}>
            in
          </Text>{" "}
          <LocationPicker />
          {viewType === "nsspall" && <NsspCountyPicker />}
          {viewType === "metrocast_forecasts" && !isEveryPlace && (
            <MetroCityPicker />
          )}
        </Title>

        {/* Each fact stays on one line; facts wrap as whole units */}
        <Group
          wrap="wrap"
          fz="sm"
          c="dimmed"
          style={{ columnGap: "var(--mantine-spacing-lg)", rowGap: 2 }}
        >
          {canEvaluate && (
            <SegmentedControl
              size="xs"
              value={isEvaluation ? "evaluation" : "forecasts"}
              onChange={(value) => setIsEvaluation(value === "evaluation")}
              data={[
                { value: "forecasts", label: "Forecasts" },
                {
                  value: "evaluation",
                  label: (
                    <>
                      Evaluation
                      <Text
                        component="sup"
                        c="red.7"
                        fw={700}
                        fz={9}
                        lh={0}
                        ml={2}
                      >
                        New
                      </Text>
                    </>
                  ),
                },
              ]}
              aria-label="Forecasts or evaluation"
              style={{ flexShrink: 0, maxWidth: "none" }}
            />
          )}
          {viewType === "metrocast_forecasts" && (
            <Anchor
              component={Link}
              to={buildForecastPath(viewType, null)}
              inherit
              style={{ alignSelf: "center" }}
            >
              MetroCast map
            </Anchor>
          )}
          {currentDataset?.hasDateSelector && !isEvaluation && (
            <Group gap={6} wrap="nowrap" align="flex-start">
              <Text span size="sm" c="dimmed" style={{ whiteSpace: "nowrap" }}>
                Forecast date
              </Text>
              <DateSelector
                compact
                selectedDates={selectedDates}
                setSelectedDates={setSelectedDates}
                availableDates={availableDates}
                activeDate={activeDate}
                setActiveDate={setActiveDate}
                loading={loading}
                multi={viewType !== "flu_peak"}
              />
            </Group>
          )}
        </Group>
      </Stack>

      <Group gap={2} wrap="nowrap">
        {viewType === "metrocast_forecasts" && (
          <Tooltip
            label="Long-term (LT) models forecast through the end of the season"
            openDelay={300}
          >
            <SegmentedControl
              size="xs"
              mr={6}
              value={metrocastSpan}
              onChange={setMetrocastSpan}
              data={[
                { value: "4wk", label: "4 weeks" },
                { value: "season", label: "Full season" },
              ]}
              aria-label="Forecast span"
            />
          </Tooltip>
        )}
        {viewType === "metrocast_forecasts" &&
          metrocastSpan === "season" &&
          !isEvaluation && (
            <Tooltip
              label="Long-term models show their weekly quantiles and their peak forecast. Hide the quantiles to see the peak alone."
              openDelay={300}
            >
              <Switch
                size="xs"
                mr={10}
                label="Quantiles"
                checked={showLongTermQuantiles}
                onChange={(e) =>
                  setShowLongTermQuantiles(e.currentTarget.checked)
                }
              />
            </Tooltip>
          )}
        {!isEvaluation && (
          <Popover position="bottom-end" shadow="md" width={360}>
            <Popover.Target>
              <Tooltip label="Display options" openDelay={300}>
                <ActionIcon
                  variant="subtle"
                  color="gray"
                  size="lg"
                  aria-label="Display options"
                >
                  <IconAdjustmentsHorizontal size={18} />
                </ActionIcon>
              </Tooltip>
            </Popover.Target>
            <Popover.Dropdown>
              <ForecastChartControls
                chartScale={chartScale}
                setChartScale={setChartScale}
                intervalVisibility={intervalVisibility}
                setIntervalVisibility={setIntervalVisibility}
                showLegend={showLegend}
                setShowLegend={setShowLegend}
                showNowcasts={showNowcasts}
                setShowNowcasts={
                  !isSurveillance && viewType !== "flu_peak"
                    ? setShowNowcasts
                    : null
                }
                showSampleTrajectories={showSampleTrajectories}
                setShowSampleTrajectories={
                  viewType === "metrocast_forecasts"
                    ? setShowSampleTrajectories
                    : null
                }
                showOtherGroundTruthSeasons={showOtherGroundTruthSeasons}
                setShowOtherGroundTruthSeasons={setShowOtherGroundTruthSeasons}
                disableOtherGroundTruthSeasons={isSurveillance}
                showIntervals={!isSurveillance}
                showHistogram={showHistogram}
                setShowHistogram={
                  viewType === "flu_forecasts" ? setShowHistogram : null
                }
                colorSeed={colorSeed}
                setColorSeed={!isSurveillance ? setColorSeed : null}
              />
            </Popover.Dropdown>
          </Popover>
        )}
        {hasChart && (
          <>
            <Tooltip label={<ShortcutHint label="Reset axes" shortcut="r" />}>
              <ActionIcon
                variant="subtle"
                size="lg"
                color="gray"
                onClick={onResetView}
                aria-label="Reset axes"
              >
                <IconZoomReset size={18} />
              </ActionIcon>
            </Tooltip>
            <Tooltip
              label={
                <ShortcutHint label="Download chart as PNG" shortcut="d" />
              }
            >
              <ActionIcon
                variant="subtle"
                size="lg"
                color="gray"
                onClick={onDownload}
                aria-label="Download chart as PNG"
              >
                <IconDownload size={18} />
              </ActionIcon>
            </Tooltip>
          </>
        )}
        <Tooltip
          label={shareCopied ? "Link copied!" : "Copy link to this view"}
        >
          <ActionIcon
            variant="subtle"
            size="lg"
            color={shareCopied ? "green" : "gray"}
            onClick={onShare}
            aria-label="Copy link to this view"
          >
            <IconShare size={18} />
          </ActionIcon>
        </Tooltip>
        <ChartInfoButton
          about={about}
          hasTargets={hasTargets}
          hasDates={Boolean(currentDataset?.hasDateSelector) && !isEvaluation}
          hasModels={Boolean(currentDataset?.hasModelSelector) && hasChart}
          hasIntervals={!isSurveillance && !isEvaluation}
          hasDownload={hasChart}
          singleDate={viewType === "flu_peak"}
        />
      </Group>
    </Group>
  );
};

export default ChartHeader;
