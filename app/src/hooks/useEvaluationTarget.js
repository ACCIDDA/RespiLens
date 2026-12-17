import { useEvaluation } from "./useEvaluation";
import { useEvaluationFile } from "./useEvaluationFile";
import { useView } from "./useView";

/**
 * The target an evaluation scores: the page's, but over every MetroCast place any
 * target scored, as each place only has one (admissions in California, ED visits
 * elsewhere). It starts with the first, ED visits, which most places have.
 * @returns {{targets: string[], target: string|null, setTarget: (target: string) => void}}
 */
export const useEvaluationTarget = () => {
  const {
    availableTargets,
    currentDataset,
    handleTargetSelect,
    selectedTarget,
  } = useView();
  const { isEveryPlace, getSetting, updateSettings } = useEvaluation();
  const { file: index } = useEvaluationFile(
    currentDataset?.dataPath,
    isEveryPlace && "evaluation",
  );
  if (!isEveryPlace || !index)
    return {
      targets: availableTargets,
      target: selectedTarget,
      setTarget: handleTargetSelect,
    };
  const targets = Object.keys(index);
  const picked = getSetting("target");
  return {
    targets,
    target: targets.includes(picked) ? picked : targets[0],
    setTarget: (target) =>
      updateSettings({ target: target === targets[0] ? null : target }),
  };
};
