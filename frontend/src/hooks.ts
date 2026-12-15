import { useEffect, useState } from "react";
import { get } from "./api";

/** Fetch JSON, optionally again every `interval` ms. Earlier data stays visible on refresh. */
export function useApi<T>(path: string | null, interval?: number) {
  const [state, setState] = useState<{ path: string | null; data?: T; error?: string }>({ path });
  useEffect(() => {
    if (!path) return;
    let active = true;
    const load = () =>
      get<T>(path).then(
        (data) => active && setState({ path, data }),
        (error: Error) => active && setState({ path, error: error.message }),
      );
    load();
    const timer = interval ? setInterval(load, interval) : undefined;
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [path, interval]);
  return state.path === path ? state : { path };
}
