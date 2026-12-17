import { useEvaluationTarget } from "../hooks/useEvaluationTarget";
import { targetDisplayNameMap } from "../utils/mapUtils";
import InlinePicker from "./InlinePicker";

// Renders nothing for views without targets (surveillance); the caller
// falls back to the dataset name.
const TargetSelector = () => {
  const { targets, target: selected, setTarget } = useEvaluationTarget();

  if (!targets || targets.length < 1) return null;

  const data = targets.map((target) => ({
    value: target,
    label: targetDisplayNameMap[target] || target,
  }));

  return (
    <InlinePicker
      value={selected}
      data={data}
      onChange={setTarget}
      dropdownWidth={360}
      shortcut="t"
      shortcutLabel="Change target"
      aria-label="Select target metric for forecasting data"
    />
  );
};

export default TargetSelector;
