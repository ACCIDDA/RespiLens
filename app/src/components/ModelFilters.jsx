import { Select } from "@mantine/core";
import { useModelListOptions } from "../hooks/useModelListOptions";

const KIND_OPTIONS = [
  { value: "all", label: "All model types" },
  { value: "ensembles", label: "Ensembles only" },
  { value: "single", label: "Exclude all ensembles" },
  { value: "noHub", label: "Exclude ensembles of hub models" },
];
const HUB_OPTIONS = [
  { value: "all", label: "Included or not in hub ensemble" },
  { value: "in", label: "Included in hub ensemble" },
  { value: "out", label: "Not included in hub ensemble" },
];

/** Filters a list of models by type and by use in the hub's ensemble. */
const ModelFilters = () => {
  const [{ kind, hub }, setOption] = useModelListOptions();
  return (
    <>
      <Select
        size="xs"
        w={250}
        data={KIND_OPTIONS}
        value={kind}
        onChange={(value) => setOption("kind", value)}
        allowDeselect={false}
        aria-label="Filter ensembles"
      />
      <Select
        size="xs"
        w={240}
        data={HUB_OPTIONS}
        value={hub}
        onChange={(value) => setOption("hub", value)}
        allowDeselect={false}
        aria-label="Filter by use in the hub's ensemble"
      />
    </>
  );
};

export default ModelFilters;
