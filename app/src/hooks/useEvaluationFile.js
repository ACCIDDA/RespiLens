import { useEffect, useState } from "react";
import { fetchJson, getDataPath } from "../utils/paths";

/** A hub's score file, or its index ("evaluation"): { file } or { error } once loaded. */
export const useEvaluationFile = (folder, name) => {
  const path = name && `${folder}/${name}.json`;
  const [state, setState] = useState({});
  useEffect(() => {
    if (!path) return undefined;
    let active = true;
    fetchJson(getDataPath(path))
      .then((file) => active && setState({ path, file }))
      .catch((error) => active && setState({ path, error }));
    return () => {
      active = false;
    };
  }, [path]);
  return path && state.path === path ? state : {};
};
