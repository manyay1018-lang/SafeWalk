(function (root) {
  function placeLocationError(error) {
    if (error && error.code === 1) return 'Location permission was denied. Search for a starting place instead.';
    if (error && error.code === 2) return 'Your current location is unavailable. Search for a starting place instead.';
    if (error && error.code === 3) return 'Location lookup timed out. Try again or search for a starting place.';
    return 'Current location is unavailable. Search for a starting place instead.';
  }

  function routeParams(start, destination, preference) {
    const valid = place => place && Number.isFinite(Number(place.latitude)) && Number.isFinite(Number(place.longitude)) &&
      Number(place.latitude) >= -90 && Number(place.latitude) <= 90 &&
      Number(place.longitude) >= -180 && Number(place.longitude) <= 180;
    if (!valid(start)) throw new Error('Choose a starting place or allow current location.');
    if (!valid(destination)) throw new Error('Search for a destination and select one of the matching places.');
    return new URLSearchParams({
      start_lat: String(start.latitude), start_lon: String(start.longitude),
      end_lat: String(destination.latitude), end_lon: String(destination.longitude),
      preference: preference || 'balanced'
    });
  }

  const api = { placeLocationError, routeParams };
  root.SafeWalkTravel = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : window);
