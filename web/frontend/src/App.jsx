import { useEffect, useRef } from 'react';
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query';
import DemandHeatmap from './components/MapView/DemandHeatmap';
import PredictionChart from './components/Dashboard/PredictionChart';
import ExplainabilityPanel from './components/Dashboard/ExplainabilityPanel';
import useAppStore from './store/appStore';

const queryClient = new QueryClient();
const API_BASE = 'http://localhost:8000/api/v1';

function fetchHeatmap(datetime) {
  return fetch(`${API_BASE}/heatmap?datetime=${datetime}`).then(r => r.json());
}

function Dashboard() {
  const {
    currentDatetime, setCurrentDatetime,
    selectedZone,
    horizonIndex, setHorizonIndex,
    isPlaying, setIsPlaying,
    advanceDatetime,
  } = useAppStore();

  const { data: heatmapData } = useQuery({
    queryKey: ['heatmap', currentDatetime],
    queryFn: () => fetchHeatmap(currentDatetime),
    staleTime: 30_000,
  });

  const intervalRef = useRef(null);
  useEffect(() => {
    if (isPlaying) {
      intervalRef.current = setInterval(() => advanceDatetime(), 800);
    } else {
      clearInterval(intervalRef.current);
    }
    return () => clearInterval(intervalRef.current);
  }, [isPlaying, advanceDatetime]);

  const HORIZON_LABELS = ['+15 min', '+30 min', '+45 min'];

  return (
    <div style={{ display: 'flex', height: '100vh', background: '#0d1117', color: '#fff', fontFamily: 'Inter, sans-serif' }}>
      {/* Map (left, main area) */}
      <div style={{ flex: 1, position: 'relative' }}>
        {/* Top bar */}
        <div style={{
          position: 'absolute', top: 0, left: 0, right: 0, zIndex: 5,
          background: 'rgba(13,17,23,0.9)', padding: '10px 16px',
          display: 'flex', alignItems: 'center', gap: 16, backdropFilter: 'blur(4px)',
        }}>
          <span style={{ fontWeight: 700, fontSize: 15, color: '#FF9800' }}>CAST-Net</span>
          <span style={{ color: '#aaa', fontSize: 13 }}>NYC Taxi Demand Forecast</span>

          {/* Time slider + display */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginLeft: 'auto' }}>
            <input
              type="datetime-local"
              value={currentDatetime.slice(0, 16)}
              min="2019-01-01T00:00"
              max="2019-06-30T23:45"
              step={15 * 60}
              onChange={(e) => setCurrentDatetime(e.target.value + ':00')}
              style={{ background: '#1a1a2e', color: '#fff', border: '1px solid #444', borderRadius: 4, padding: '3px 8px', fontSize: 12 }}
            />
            <button
              onClick={() => setIsPlaying(!isPlaying)}
              style={{ background: isPlaying ? '#f44' : '#4CAF50', color: '#fff', border: 'none', borderRadius: 4, padding: '4px 12px', cursor: 'pointer', fontSize: 12 }}
            >
              {isPlaying ? '⏹ Stop' : '▶ Play'}
            </button>
          </div>

          {/* Horizon selector */}
          <div style={{ display: 'flex', gap: 4 }}>
            {HORIZON_LABELS.map((label, i) => (
              <button
                key={i}
                onClick={() => setHorizonIndex(i)}
                style={{
                  background: horizonIndex === i ? '#FF9800' : '#1a1a2e',
                  color: '#fff', border: '1px solid #444',
                  borderRadius: 4, padding: '3px 10px', cursor: 'pointer', fontSize: 12,
                }}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <DemandHeatmap geojsonData={heatmapData?.zones} />
      </div>

      {/* Right sidebar */}
      <div style={{ width: 320, background: '#161b22', borderLeft: '1px solid #30363d', overflowY: 'auto', display: 'flex', flexDirection: 'column' }}>
        <div style={{ padding: '12px 16px', borderBottom: '1px solid #30363d' }}>
          <div style={{ color: '#aaa', fontSize: 11 }}>SELECTED ZONE</div>
          <div style={{ fontSize: 18, fontWeight: 700, color: '#FF9800' }}>
            {selectedZone ? `Zone ${selectedZone}` : '—'}
          </div>
        </div>

        {/* Routing weights summary */}
        {heatmapData?.routing_weights && (
          <div style={{ padding: '10px 16px', borderBottom: '1px solid #30363d', fontSize: 12, color: '#aaa' }}>
            <div style={{ color: '#fff', fontWeight: 600, marginBottom: 4 }}>Current GCR Weights</div>
            <span style={{ color: '#2196F3' }}>α₁={heatmapData.routing_weights.alpha1?.toFixed(3)}</span>{'  '}
            <span style={{ color: '#FF9800' }}>α₂={heatmapData.routing_weights.alpha2?.toFixed(3)}</span>{'  '}
            <span style={{ color: '#4CAF50' }}>α₃={heatmapData.routing_weights.alpha3?.toFixed(3)}</span>
          </div>
        )}

        <PredictionChart />
        <div style={{ borderTop: '1px solid #30363d' }}>
          <ExplainabilityPanel />
        </div>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <Dashboard />
    </QueryClientProvider>
  );
}
