import { forwardRef } from "react";
import { UnstyledButton } from "@mantine/core";
import { IconChevronRight, IconPlus } from "@tabler/icons-react";

const AddPickerButton = forwardRef(function AddPickerButton(
  { children, className, ...props },
  ref,
) {
  return (
    <UnstyledButton
      ref={ref}
      className={`respilens-inline-picker ${className ?? ""}`}
      fz="sm"
      {...props}
    >
      <IconChevronRight
        size={16}
        className="respilens-add-chevron"
        aria-hidden="true"
      />
      {children}
      <IconPlus className="respilens-inline-picker-caret" aria-hidden="true" />
    </UnstyledButton>
  );
});

export default AddPickerButton;
