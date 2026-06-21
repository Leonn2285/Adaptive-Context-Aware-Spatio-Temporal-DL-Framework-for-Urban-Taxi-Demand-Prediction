/**
 * PredictionChart.jsx
 * Recharts line chart showing 3-step ahead demand prediction for a selected zone.
 */
import { useQuery } from '@tanstack/react-query';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, ReferenceLine,
} from 'recharts';
import useAppStore from '../../store/appStore';

const API_BASE = 'http://localhost:8000/api/v1';

function fetchPrediction(zoneId, datetime) {
  return fetch(`${API_BASE}/predictions/${zoneId}?datetime=${datetime}`).then(r => r.json());
}

export default function PredictionChart() {
  const { selectedZone, currentDatetime } = useAppStore();

  const { data, isLoading, error } = useQuery({
    queryKey: ['prediction', selectedZone, currentDatetime],
    queryFn: () => fetchPrediction(selectedZone, currentDatetime),
    enabled: !!selectedZone,
    staleTime: 60_000,
  });

  if (!selectedZone) {
    return (
      <div style={{ padding: 24, color: '#aaa', textAlign: 'center' }}>
        Click a zone on the map to see demand predictions.
      </div>
    );
  }
  if (isLoading) return <div style={{ padding: 24, color: '#aaa' }}>Loading...</div>;
  if (error || data?.error) return <div style={{ padding: 24, color: '#f44' }}>Error: {data?.error || 'Failed to load'}</div>;

  const chartData = [
    { time: 'Now',  demand: null },
    { time: '+15m', demand: data.predictions?.[0] ?? 0 },
    { time: '+30m', demand: data.predictions?.[1] ?? 0 },
    { time: '+45m', demand: data.predictions?.[2] ?? 0 },
  ];

  return (
    <div style={{ padding: '12px 8px' }}>
      <div style={{ color: '#fff', fontWeight: 600, marginBottom: 8, fontSize: 14 }}>
        Zone {selectedZone} — Demand Forecast
      </div>
      <div style={{ color: '#aaa', fontSize: 12, marginBottom: 12 }}>{currentDatetime}</div>
      <ResponsiveContainer width="100%" height={200}>
        <LineChart data={chartData} margin={{ top: 5, right: 16, left: 0, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#333" />
          <XAxis dataKey="time" stroke="#aaa" tick={{ fontSize: 11 }} />
          <YAxis stroke="#aaa" tick={{ fontSize: 11 }} label={{ value: 'Trips', angle: -90, position: 'insideLeft', fill: '#aaa', fontSize: 11 }} />
          <Tooltip contentStyle={{ background: '#1a1a2e', border: '1px solid #444', color: '#fff' }} />
          <ReferenceLine y={0} stroke="#555" />
          <Line
            type="monotone"
            dataKey="demand"
            stroke="#FF9800"
            strokeWidth={2}
            dot={{ fill: '#FF9800', r: 5 }}
            name="Predicted Demand"
            connectNulls={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
