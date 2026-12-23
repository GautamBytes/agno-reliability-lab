import React, { useEffect, useState } from 'react';
import { Activity, GitBranch, Layers, RotateCcw } from 'lucide-react';
import { api, type Workflow } from './api';
import { FlightRecorderTab } from './components/FlightRecorderTab';
import { MemoryDebuggerTab } from './components/MemoryDebuggerTab';
import { SharedIncidentBar } from './components/SharedIncidentBar';
import { SlackRoutingTab } from './components/SlackRoutingTab';
import type { HealthInfo, IncidentResponse } from './types';

type TabId = 'recorder' | 'slack' | 'memory';

const TABS: Array<{ id: TabId; label: string; shortLabel: string; Icon: typeof Activity }> = [
  { id: 'recorder', label: '1. Flight Recorder', shortLabel: '1. Recorder', Icon: Activity },
  { id: 'slack', label: '2. Slack Routing', shortLabel: '2. Routing', Icon: GitBranch },
  { id: 'memory', label: '3. Memory Debugger', shortLabel: '3. Memory', Icon: Layers },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('recorder');
  const [workflow, setWorkflow] = useState<Workflow>('webhook');
  const inventory = activeTab === 'recorder' && workflow === 'inventory';
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [incidentData, setIncidentData] = useState<IncidentResponse | null>(null);
  const [problem, setProblem] = useState('');
  const [notice, setNotice] = useState('');
  const gateSkippedIncident = incidentData?.gate_skipped === true;
  const [resetNonce, setResetNonce] = useState<number>(0);
  const [resetting, setResetting] = useState<boolean>(false);

  useEffect(() => {
    let active = true;
    Promise.all([api.health(), api.incident()]).then(([info, example]) => {
      if (!active) return;
      setHealth(info);
      setIncidentData(example);
    }).catch(() => {
      if (active) setProblem('Could not load the local incident. Check the server and refresh.');
    });
    return () => { active = false; };
  }, []);

  const handleReset = async () => {
    setResetting(true);
    setProblem('');
    setNotice('');
    try {
      await api.reset();
      setWorkflow('webhook');
      setResetNonce(n => n + 1);
      setNotice('Demo reset. Saved reviews are unchanged.');
    } catch {
      setProblem('Reset failed. Your previous view is still open.');
    } finally {
      setResetting(false);
    }
  };

  const handleTabKeyDown = (e: React.KeyboardEvent, idx: number) => {
    const positions: Record<string, number> = {
      ArrowRight: (idx + 1) % TABS.length,
      ArrowLeft: (idx + TABS.length - 1) % TABS.length,
      Home: 0, End: TABS.length - 1,
    };
    const target = TABS[positions[e.key]];
    if (!target) return;
    e.preventDefault();
    if (target.id !== 'recorder') setWorkflow('webhook');
    setActiveTab(target.id);
    document.getElementById('tab-' + target.id)?.focus();
  };

  return (
    <div className="min-h-screen bg-canvas text-ink">
      <header className="border-b bg-surface">
        <div className="max-w-7xl mx-auto px-3 sm:px-5 flex flex-wrap items-center gap-x-3 py-2 gap-y-2">
          <div className="flex items-center gap-2.5 mr-auto">
            <svg width="27" height="27" viewBox="0 0 28 28" aria-hidden="true">
              <rect width="28" height="28" rx="7" fill="#FF633C"/>
              <path d="M4 16h5l3-9 4 14 3-9 2 4h3" stroke="#141416" strokeWidth="2.4" fill="none" strokeLinejoin="round"/>
            </svg>
            <h1 className="font-semibold tracking-tight text-base">Agno Reliability Lab</h1>
            {health && <span className="hidden xl:inline text-xs text-muted border-l pl-3" title={health.model.repo_id}>
              SDK {health.agno_version} · {inventory ? 'Scripted model' : health.model.repo_id.split('/').pop()?.replace('-Instruct-4bit','')}
            </span>}
          </div>
          <nav role="tablist" aria-label="Workbench workflows" className="order-last lg:order-none w-full lg:w-auto grid grid-cols-3 lg:flex gap-1">
            {TABS.map(({id,label,shortLabel,Icon},idx) => (
              <button key={id} id={'tab-'+id} role="tab" aria-selected={activeTab===id} aria-controls={'panel-'+id}
                tabIndex={activeTab===id?0:-1} onKeyDown={e=>handleTabKeyDown(e,idx)}
                onClick={()=>{ if (id !== 'recorder') setWorkflow('webhook'); setActiveTab(id); }}
                className="lab-tab flex items-center justify-center gap-1.5 rounded-md py-2 sm:px-3 text-xs sm:text-sm font-medium">
                <Icon size={15} className="hidden sm:block" aria-hidden="true"/>
                <span className="hidden sm:inline">{label}</span><span className="sm:hidden">{shortLabel}</span>
              </button>
            ))}
          </nav>
          <button type="button" onClick={handleReset} disabled={resetting} aria-label="Reset workbench state"
            title="Reset this demo and the current recording. Saved labels are kept."
            className="flex items-center gap-1.5 px-2 py-2 rounded text-xs text-muted hover:text-ink disabled:opacity-50">
            <RotateCcw size={15}/> {resetting?'Resetting…':'Reset'}
          </button>
        </div>
      </header>
      <main className="max-w-7xl mx-auto px-3 sm:px-5 py-2.5">
        {problem && <p role="alert" className="text-destructive">{problem}</p>}
        <span role="status" className="sr-only">{notice}</span>
        {inventory ? (
          <section className="flex flex-wrap items-center gap-2 px-1 py-2 mb-2.5 text-sm">
            <span className="rounded border bg-elevated px-2 py-1 font-mono uppercase text-xs text-muted">Inventory example</span>
            “How many A17 units are in the north warehouse?”
          </section>
        ) : <SharedIncidentBar key={resetNonce} incidentData={incidentData} gateSkippedIncident={gateSkippedIncident}/>}
        {TABS.map(({id})=><div key={id} id={'panel-'+id} hidden={id!==activeTab} role="tabpanel" aria-labelledby={'tab-'+id}>
          {id===activeTab && (
            id==='recorder'? <FlightRecorderTab onWorkflowChange={setWorkflow} resetNonce={resetNonce} gateSkippedIncident={gateSkippedIncident}/> :
            id==='slack'? <SlackRoutingTab resetNonce={resetNonce}/> :
            <MemoryDebuggerTab resetNonce={resetNonce}/>
          )}
        </div>)}
      </main>
    </div>
  );
}
