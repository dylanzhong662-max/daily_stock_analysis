/** TradingAgents 5 档评级对应的徽章样式。 */
type BadgeVariant = 'success' | 'danger' | 'default' | 'warning';

export function ratingVariant(rating?: string | null): BadgeVariant {
  switch ((rating || '').toLowerCase()) {
    case 'buy':
    case 'overweight':
      return 'success';
    case 'underweight':
    case 'sell':
      return 'danger';
    case 'hold':
      return 'default';
    default:
      return 'warning';
  }
}
