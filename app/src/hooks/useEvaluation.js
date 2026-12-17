import { useLocation, useNavigate, useSearchParams } from "react-router-dom";
import {
  buildForecastPath,
  isEvaluationPathname,
  isMetrocastRoot,
  setEvaluationInPathname,
} from "../utils/forecastRoutes";
import { useView } from "./useView";

// The forecast pages whose models are scored (scripts/evaluation_scores.py)
const EVALUATED_VIEWS = new Set([
  "flu_forecasts",
  "rsv_forecasts",
  "covid_forecasts",
  "metrocast_forecasts",
]);
const SHOWN = ["table", "time", "heatmap"];

/**
 * The forecast pages' evaluation, in place of the chart at /forecasts/<hub>/evaluation.
 * What it shows (eval) and its settings (eval_*) are in the address too, so links keep them.
 */
export const useEvaluation = () => {
  const { viewType, currentDataset, selectedLocation, selectedModels } =
    useView();
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const canEvaluate = EVALUATED_VIEWS.has(viewType);
  const isEvaluation = canEvaluate && isEvaluationPathname(pathname);
  // MetroCast has no national page: its scores start with every place,
  // unless the address names one
  const isEveryPlace =
    isEvaluation &&
    viewType === "metrocast_forecasts" &&
    (params.get("eval_place") ||
      (isMetrocastRoot(pathname) ? "every" : "one")) === "every";

  return {
    canEvaluate,
    isEvaluation,
    // What is on screen: "table", "time" or "heatmap"
    shown: SHOWN.includes(params.get("eval")) ? params.get("eval") : "table",
    // The forecast chart's selection. The address also keeps those without a
    // forecast there (e.g. no national one), which may be scored
    selectedModels:
      params.get(`${currentDataset?.prefix}_models`)?.split(",") ||
      selectedModels,
    getSetting: (key) => params.get(`eval_${key}`),
    isEveryPlace,
    setIsEvaluation: (on) => {
      const next = new URLSearchParams(params);
      for (const key of [...next.keys()])
        if (key.startsWith("eval")) next.delete(key);
      navigate({
        // One place scored without being in the address
        pathname:
          !on && isMetrocastRoot(pathname) && !isEveryPlace
            ? buildForecastPath(viewType, selectedLocation)
            : setEvaluationInPathname(pathname, on),
        search: next.toString(),
      });
    },
    show: (value) =>
      setParams(
        (current) => {
          const next = new URLSearchParams(current);
          if (value === "table") next.delete("eval");
          else next.set("eval", value);
          return next;
        },
        { replace: true },
      ),
    // `changes`: null goes back to the default
    updateSettings: (changes) =>
      setParams(
        (current) => {
          const next = new URLSearchParams(current);
          Object.entries(changes).forEach(([key, value]) =>
            value === null
              ? next.delete(`eval_${key}`)
              : next.set(`eval_${key}`, value),
          );
          return next;
        },
        { replace: true },
      ),
  };
};
