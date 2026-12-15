import { useEffect, useState } from "react";
import type { Health, RunSummary } from "./api";
import { Message } from "./components/ui";
import { useApi } from "./hooks";
import { Analysis } from "./pages/Analysis";
import { Evaluation } from "./pages/Evaluation";
import { Hospitals } from "./pages/Hospitals";
import { Overview } from "./pages/Overview";
import { Privacy } from "./pages/Privacy";
import { Training } from "./pages/Training";

export interface PageProps { health: Health; runs: RunSummary[] }

const PAGES = [
  ["overview", "Overview", Overview],
  ["hospitals", "Hospital network", Hospitals],
  ["training", "Federated training", Training],
  ["analysis", "ECG analysis", Analysis],
  ["evaluation", "Model evaluation", Evaluation],
  ["privacy", "Privacy", Privacy],
] as const;

const currentPage = () => window.location.hash.slice(2) || "overview";

export function App() {
  const [page, setPage] = useState(currentPage);
  const health = useApi<Health>("/health", 5000);
  const runs = useApi<RunSummary[]>("/runs", 5000);
  useEffect(() => {
    const update = () => {
      setPage(currentPage());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  const [, title, Page] = PAGES.find(([id]) => id === page) ?? PAGES[0];
  return (
    <div className="app">
      <header className="sidebar">
        <a className="brand" href="#/overview"><img src="/icon.svg" alt="" /><span>CardioFed AI</span></a>
        <nav aria-label="Pages">
          {PAGES.map(([id, name]) => (
            <a key={id} href={`#/${id}`} aria-current={name === title ? "page" : undefined}>{name}</a>
          ))}
        </nav>
        <p className="disclaimer">Research prototype. Not a medical device and not for clinical use.</p>
      </header>
      <main>
        <h1>{title}</h1>
        {health.data && runs.data
          ? <Page health={health.data} runs={runs.data} />
          : <Message error={health.error ?? runs.error} />}
      </main>
    </div>
  );
}
