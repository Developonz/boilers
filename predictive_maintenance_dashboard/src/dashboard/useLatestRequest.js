import { useMemo } from "react";

/** Own one cancellable request and a monotonically increasing sequence. */
export function useLatestRequest() {
  return useMemo(() => {
    let sequence = 0;
    let active = null;

    function cancel() {
      sequence += 1;
      active?.abort();
      active = null;
    }

    function start() {
      cancel();
      const controller = new AbortController();
      const id = sequence;
      active = controller;
      const isCurrent = () => id === sequence;

      return {
        id,
        signal: controller.signal,
        isCurrent,
        finish() {
          if (!isCurrent()) return false;
          active = null;
          return true;
        },
      };
    }

    return { start, cancel, isPending: () => active !== null };
  }, []);
}
