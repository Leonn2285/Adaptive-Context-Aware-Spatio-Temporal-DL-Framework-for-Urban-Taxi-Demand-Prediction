/**
 * ExplainabilityPanel.jsx
 * Shows GCR routing weights (α₁,α₂,α₃) and context feature values
 * for the selected zone and datetime.
 */
import { useQuery } from '@tanstack/react-query';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import useAppStore from '../../store/appStore';

const API_BASE = 'http://localhost:8000/api/v1';

const ALPHA_COLORS = ['#2196F3', '#FF9800', '#4CAF50'];

function fetchExplanation(zoneId, datetime) {
  return fetch(`${API_BASE}/explain/${zoneId}?datetime=${datetime}`).then(r => r.json());
}

export default function ExplainabilityPanel() {
  const { selectedZone, currentDatetime } = useAppStore();

  const { data, isLoading } = useQuery({
    queryKey: ['explain', selectedZone, currentDatetime],
    queryFn: () => fetchExplanation(selectedZone, currentDatetime),
    enabled: !!selectedZone,
    staleTime: 60_000,
  });

  if (!selectedZone) return null;
  if (isLoading || !data || data.error) return null;

  const alphas = [
    { name: 'α₁ Spatial',     value: data.routing_weights?.alpha1 ?? 0, color: ALPHA_COLORS[0] },
    { name: 'α₂ Temporal',    value: data.routing_weights?.alpha2 ?? 0, color: ALPHA_COLORS[1] },
    { name: 'α₃ Interaction', value: data.routing_weights?.alpha3 ?? 0, color: ALPHA_COLORS[2] },
  ];

  const top5ctx = (data.context_features ?? [])
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, 5);

  return (
    <div style={{ padding: '12px 8px' }}>
      {/* GCR Routing Weights */}
      <div style={{ color: '#fff', fontWeight: 600, fontSize: 13, marginBottom: 6 }}>
        GCR Routing Weights
      </div>
      <ResponsiveContainer width="100%" height={80}>
        <BarChart data={alphas} layout="vertical" margin={{ left: 80, right: 16 }}>
          <XAxis type="number" domain={[0, 1]} tick={{ fontSize: 10, fill: '#aaa' }} />
          <YAxis type="category" dataKey="name" tick={{ fontSize: 11, fill: '#ddd' }} width={80} />
          <Tooltip
            formatter={(v) => v.toFixed(3)}
            contentStyle={{ background: '#1a1a2e', border: '1px solid #444', color: '#fff' }}
          />
          <Bar dataKey="value" radius={3}>
            {alphas.map((a, i) => <Cell key={i} fill={a.color} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>

      {/* Context Feature Values */}
      <div style={{ color: '#fff', fontWeight: 600, fontSize: 13, margin: '12px 0 6px' }}>
        Active Context (Top Features)
      </div>
      <div style={{ fontSize: 11, color: '#ccc' }}>
        {top5ctx.map((f) => (
          <div key={f.name} style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 3 }}>
            <span>{f.name}</span>
            <span style={{ color: '#FF9800', fontWeight: 600 }}>{f.value.toFixed(3)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
