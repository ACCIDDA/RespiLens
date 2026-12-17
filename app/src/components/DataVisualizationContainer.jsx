import { useState, useEffect, useRef } from "react";
import { Stack, Container, Title, Text } from "@mantine/core";
import { useView } from "../hooks/useView";
import { useEvaluation } from "../hooks/useEvaluation";
import { FLU_PEAK_OBSERVED_TARGET } from "../utils/surveillanceOverlays";
import { useSurveillanceOverlays } from "../hooks/useSurveillanceOverlays";
import ChartHeader from "./ChartHeader";
import SurveillanceOverlayPicker from "./SurveillanceOverlayPicker";
import { ChartAboutContext } from "../contexts/ChartAboutContext";
import { getChartAbout } from "../config/aboutHubs";
import { ChartResetContext } from "../contexts/ChartResetContext";
import { ChartRangeContext } from "../contexts/ChartRangeContext";
import LocationPicker from "./LocationPicker";
import KeyboardShortcutsModal from "./KeyboardShortcutsModal";
import ViewSwitchboard from "./ViewSwitchboard";
import ErrorBoundary from "./ErrorBoundary";
import FrontPage, {
  FrontPageAnnouncements,
  EvaluationAnnouncement,
  FluSightStartAnnouncement,
  MetroCastStartAnnouncement,
  StateSummaryAnnouncement,
} from "./FrontPage";
import { useClipboard } from "@mantine/hooks";
import Seo from "./Seo";
import { resolvePlotLocationDisplayName } from "../utils/plotLocationDisplay";
import { downloadChartPng } from "../utils/downloadChartPng";

const DataVisualizationContainer = ({ disableSeo = false, aboveHeader }) => {
  const {
    selectedLocation,
    data,
    metadata,
    loading,
    error,
    availableDates,
    models,
    selectedModels,
    setSelectedModels,
    selectedDates,
    setSelectedDates,
    activeDate,
    setActiveDate,
    viewType,
    currentDataset,
    selectedColumns,
    setSelectedColumns,
    selectedTarget,
    peaks,
    availablePeakDates,
    availablePeakModels,
  } = useView();
  const { isEvaluation, isEveryPlace } = useEvaluation();
  const plotTarget =
    viewType === "flu_peak"
      ? FLU_PEAK_OBSERVED_TARGET
      : selectedTarget ||
        (viewType === "fludetailed" ? "wk inc flu hosp" : null);
  const surveillance = useSurveillanceOverlays(
    viewType,
    plotTarget,
    data?.metadata,
  );

  const [windowSize, setWindowSize] = useState({
    width: window.innerWidth,
    height: window.innerHeight,
  });
  const clipboard = useClipboard({ timeout: 2000 });
  const chartAreaRef = useRef(null);

  // The chart header's download: the view's main chart, as a PNG
  const handleDownload = () => {
    // A view can name its file after what it shows
    const name = chartAreaRef.current?.querySelector("[data-download-name]")
      ?.dataset.downloadName;
    downloadChartPng(chartAreaRef.current, name || viewType, {
      useRoute: !name,
    });
  };

  // Each chart's zoomed time range, kept while views remount
  const rangeStore = useRef({});

  const [resetCount, setResetCount] = useState(0);
  const handleResetView = () => setResetCount((count) => count + 1);

  const chartAbout = getChartAbout(viewType, isEvaluation);

  useEffect(() => {
    const handleResize = () =>
      setWindowSize({ width: window.innerWidth, height: window.innerHeight });
    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, []);

  const handleShare = () => {
    const url = window.location.href;
    clipboard.copy(url);
  };

  // for when switching from one flu view to flu_peak and there are multiple dates selected
  useEffect(() => {
    if (viewType === "flu_peak" && selectedDates.length > 1) {
      // keep only the active date, or the first date if activeDate isn't set
      const singleDate = activeDate || selectedDates[0];
      setSelectedDates([singleDate]);
    }
  }, [viewType, selectedDates, activeDate, setSelectedDates]);

  // "RespiLens | Flu Forecasts | Peak Forecasts | California": names, not
  // codes, and one title per address so analytics can tell the pages apart
  const locationName = resolvePlotLocationDisplayName(selectedLocation);
  const variantLabel =
    currentDataset && viewType !== currentDataset.defaultView
      ? currentDataset.views.find((view) => view.value === viewType)?.label
      : null;
  const forecastTitle = [
    "RespiLens",
    currentDataset?.fullName || "Forecasts",
    variantLabel,
    isEvaluation && "Evaluation",
    isEveryPlace ? "All places" : locationName,
  ]
    .filter(Boolean)
    .join(" | ");

  if (viewType === "frontpage") {
    return (
      <ErrorBoundary onReset={() => window.location.reload()}>
        {!disableSeo && (
          <Seo
            title={`RespiLens | Forecasts | ${locationName}`}
            description="Explore respiratory disease forecasts and surveillance data for influenza, COVID-19, RSV, and hospital respiratory metrics across the United States."
          />
        )}
        <FrontPageAnnouncements />
        {aboveHeader}
        <Container size="xl" pt="md" pb="xl" style={{ maxWidth: "1400px" }}>
          <Stack gap="lg">
            <Title order={2} fz={{ base: 20, sm: 24 }} fw={600}>
              <Text span inherit c="dimmed" fw={400}>
                Overview for
              </Text>{" "}
              <LocationPicker />
            </Title>
            <FrontPage />
          </Stack>
          <KeyboardShortcutsModal
            hasTargets={false}
            hasDates={false}
            hasModels={false}
            hasIntervals={false}
            hasDownload={false}
          />
        </Container>
      </ErrorBoundary>
    );
  }

  return (
    <ErrorBoundary onReset={() => window.location.reload()}>
      {!disableSeo && (
        <Seo
          title={forecastTitle}
          description={`View ${currentDataset?.fullName || "respiratory disease forecasts"} in RespiLens with model projections, observed trends, and state-level respiratory disease activity.`}
        />
      )}
      <StateSummaryAnnouncement />
      <EvaluationAnnouncement />
      {currentDataset?.shortName === "flu" && <FluSightStartAnnouncement />}
      {currentDataset?.shortName === "metrocast" && (
        <MetroCastStartAnnouncement />
      )}
      {aboveHeader}
      <ChartAboutContext.Provider value={chartAbout}>
        <ChartResetContext.Provider value={resetCount}>
          <ChartRangeContext.Provider value={rangeStore}>
            <Container size="xl" pt="md" pb="xl" style={{ maxWidth: "1400px" }}>
              <Stack gap="lg">
                <Stack gap="md" style={{ minHeight: "78vh" }}>
                  <ChartHeader
                    onShare={handleShare}
                    shareCopied={clipboard.copied}
                    onDownload={handleDownload}
                    onResetView={handleResetView}
                  />
                  <div ref={chartAreaRef} style={{ flex: 1, minHeight: 0 }}>
                    <ViewSwitchboard
                      viewType={viewType}
                      location={selectedLocation}
                      data={data}
                      metadata={metadata}
                      loading={loading}
                      error={error}
                      availableDates={availableDates}
                      models={models}
                      selectedDates={selectedDates}
                      selectedModels={selectedModels}
                      setSelectedDates={setSelectedDates}
                      setActiveDate={setActiveDate}
                      setSelectedModels={setSelectedModels}
                      selectedColumns={selectedColumns}
                      setSelectedColumns={setSelectedColumns}
                      windowSize={windowSize}
                      selectedTarget={selectedTarget}
                      surveillancePicker={
                        <SurveillanceOverlayPicker
                          key={`${viewType}:${plotTarget}:${selectedLocation}`}
                          defaultPathogen={
                            currentDataset?.shortName === "metrocast"
                              ? "flu"
                              : currentDataset?.shortName
                          }
                          overlay={surveillance}
                        />
                      }
                      surveillanceTraces={surveillance.traces}
                      selectedSurveillance={surveillance.selected}
                      isEvaluation={isEvaluation}
                      peaks={peaks}
                      availablePeakDates={availablePeakDates}
                      availablePeakModels={availablePeakModels}
                    />
                  </div>
                </Stack>
              </Stack>
            </Container>
          </ChartRangeContext.Provider>
        </ChartResetContext.Provider>
      </ChartAboutContext.Provider>
    </ErrorBoundary>
  );
};

export default DataVisualizationContainer;
