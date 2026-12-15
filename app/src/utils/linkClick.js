// Let the browser handle modified clicks and middle-clicks on real links.
export const onPlainClick = (action) => (event) => {
  if (
    event.defaultPrevented ||
    event.button !== 0 ||
    event.metaKey ||
    event.ctrlKey ||
    event.shiftKey ||
    event.altKey
  )
    return;

  event.preventDefault();
  action();
};
