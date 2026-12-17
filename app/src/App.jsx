import {
  BrowserRouter as Router,
  Routes,
  Route,
  Navigate,
  useLocation,
  useParams,
} from "react-router-dom";
import { HelmetProvider } from "react-helmet-async";
import { ViewProvider } from "./contexts/ViewContext";
import { useView } from "./hooks/useView";
import DataVisualizationContainer from "./components/DataVisualizationContainer";
import NarrativeBrowser from "./components/narratives/NarrativeBrowser";
import SlideNarrativeViewer from "./components/narratives/SlideNarrativeViewer";
import ForecastleGame from "./components/forecastle/ForecastleGame";
import ForecastCheckerDashboard from "./components/forecastchecker/ForecastCheckerDashboard";
import Documentation from "./components/forecastchecker/Documentation";
import TournamentDashboard from "./components/tournament/TournamentDashboard";
import AnalyticsTracker from "./components/AnalyticsTracker";
import ChristmasLights from "./components/layout/ChristmasLights";
import UnifiedAppShell from "./components/layout/UnifiedAppShell";
import ReportingDelayPage from "./components/reporting/ReportingDelayPage";
import ToolsPage from "./components/tools/ToolsPage";
import AboutPage from "./components/AboutPage";
import NotFoundPage from "./components/NotFoundPage";
import MyPrivateHub from "./components/my-private-hub/MyPrivateHub";
import StateSummaryPage from "./components/summary/StateSummaryPage";
import MetroCastIndex from "./components/MetroCastIndex";
import StateSummaryIndex from "./components/summary/StateSummaryIndex";
import { Center, Text } from "@mantine/core";
import { ENABLED_TOURNAMENTS } from "./config";
import {
  buildForecastPath,
  getForecastRouteError,
  isEvaluationPathname,
  isMetrocastRoot,
  setEvaluationInPathname,
  isFrontPageLocation,
} from "./utils/forecastRoutes";

const ForecastApp = () => {
  // This component uses the view context, so it must be inside the provider.
  const { selectedLocation } = useView();

  if (!selectedLocation) {
    return (
      <Center h="100%">
        <Text c="dimmed" size="lg">
          Select a state to view forecasts
        </Text>
      </Center>
    );
  }
  return <DataVisualizationContainer aboveHeader={<ChristmasLights />} />;
};

// /forecasts/... and /surveillance/...: a mistyped hub, view or state used
// to fall through to the front page under the address the reader typed.
const ForecastRoute = () => {
  const { pathname, search } = useLocation();
  const routeError = getForecastRouteError(pathname);

  // The evaluation's first links: /forecasts/flusight?eval=table
  const params = new URLSearchParams(search);
  const evaluationPathname = setEvaluationInPathname(pathname, true);
  if (!routeError && params.has("eval") && evaluationPathname !== pathname) {
    if (params.get("eval") === "table") params.delete("eval");
    return (
      <Navigate
        to={{ pathname: evaluationPathname, search: params.toString() }}
        replace
      />
    );
  }

  if (isMetrocastRoot(pathname) && !isEvaluationPathname(pathname)) {
    // Links to a chart from when this address was Colorado's
    const isChartLink = [...params.keys()].some(
      (key) => key === "dates" || key.startsWith("metrocast_"),
    );
    return isChartLink ? (
      <Navigate
        to={{
          pathname: buildForecastPath("metrocast_forecasts", "colorado"),
          search,
        }}
        replace
      />
    ) : (
      <MetroCastIndex />
    );
  }

  return routeError ? <NotFoundPage {...routeError} /> : <ForecastApp />;
};

// /AR, /US: the front page for one location. A code no hub carries is not
// an address, so it 404s instead of quietly showing the US front page.
const FrontPageLocationRoute = () => {
  const { location } = useParams();

  return isFrontPageLocation(location) ? <ForecastApp /> : <NotFoundPage />;
};

// We create this new component to hold our main layout.
// It can safely use hooks because it will be inside the Router and Provider.
const AppLayout = () => {
  // <ShutdownBanner />  was below UnifiedAppShell, should we need it again
  return (
    <UnifiedAppShell>
      <Routes>
        <Route path="/" element={<ForecastApp />} />
        <Route path="/forecasts" element={<Navigate to="/" replace />} />
        <Route path="/forecasts/*" element={<ForecastRoute />} />
        <Route
          path="/surveillance"
          element={<Navigate to="/surveillance/nhsn" replace />}
        />
        <Route path="/surveillance/*" element={<ForecastRoute />} />
        <Route path="/narratives" element={<NarrativeBrowser />} />
        <Route path="/narratives/:id" element={<SlideNarrativeViewer />} />
        <Route path="/forecastle" element={<ForecastleGame />} />
        {ENABLED_TOURNAMENTS.map((tournament) => (
          <Route
            key={tournament.id}
            path={tournament.path}
            element={<TournamentDashboard tournamentConfig={tournament} />}
          />
        ))}
        <Route path="/about" element={<AboutPage />} />
        <Route path="/toolbox" element={<ToolsPage />} />
        <Route
          path="/toolbox/forecast-checker"
          element={<ForecastCheckerDashboard />}
        />
        <Route
          path="/toolbox/forecast-checker/documentation"
          element={<Documentation />}
        />
        <Route
          path="/toolbox/forecast-checker/:hub"
          element={<ForecastCheckerDashboard />}
        />
        <Route
          path="/toolbox/reporting-triangle"
          element={<ReportingDelayPage />}
        />
        <Route path="/toolbox/my-private-hub" element={<MyPrivateHub />} />
        {/* State summaries: a map to pick one, then /summary/UT/2026-10-24 */}
        <Route path="/summary" element={<StateSummaryIndex />} />
        <Route path="/summary/:location" element={<StateSummaryPage />} />
        <Route path="/summary/:location/:date" element={<StateSummaryPage />} />
        {/* Front page for a state: /AR (static routes rank first) */}
        <Route path="/:location" element={<FrontPageLocationRoute />} />
        <Route path="*" element={<NotFoundPage />} />
      </Routes>
    </UnifiedAppShell>
  );
};

const App = () => {
  return (
    <HelmetProvider>
      <Router>
        <AnalyticsTracker />
        <ViewProvider>
          <AppLayout />
        </ViewProvider>
      </Router>
    </HelmetProvider>
  );
};

export default App;
