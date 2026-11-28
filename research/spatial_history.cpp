// Match a current image against a jittered history view. Build with C++17 and OpenMP.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
struct Vec {
    double x, y, z;
};
static Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec operator*(Vec a, double t) { return {a.x * t, a.y * t, a.z * t}; }
static double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static Vec fp32(Vec p) { return {float(p.x), float(p.y), float(p.z)}; }
struct Plane {
    Vec det, u, v;
    double t;
    int id;
};
struct Hit {
    double depth;
    int id;
};
struct Sample {
    Hit slot[4];
};
extern "C" EXPORT void match_view_gap(int width, int height, int hw, int hh, const Vec *targets,
                                  const int *ids, const double *tolerance, const Vec *triangles,
                                  int count, const Vec *currentBasis, const Vec *basis, double jx, double jy,
                                  double gap, uint8_t *output) {
    const Vec eye = basis[0], f = basis[1], r = basis[2], up = cross(r, f);
    std::vector<Plane> planes;
    for (int i = 0; i < count; i++) {
        Vec a = triangles[3 * i], e1 = triangles[3 * i + 1] - a, e2 = triangles[3 * i + 2] - a;
        Vec delta = eye - a, q = cross(delta, e1);
        double t = dot(e2, q);
        if (std::abs(t) >= 1e-12)
            planes.push_back({cross(e2, e1), cross(e2, delta), q, t, i});
    }
    // Only rasterize the part of this view reached by a current surface hit.
    struct Pixel {
        int x = -100, y = -100;
        double fx = 0, fy = 0;
    };
    std::vector<Pixel> footprint(width * height);
    int xmin = hw, xmax = -1, ymin = hh, ymax = -1;
    for (int i = 0; i < width * height; i++) {
        if (ids[i] < 0)
            continue;
        // Project stored FP32 geometry with double intermediates (CPU high-precision reference).
        Vec now = fp32(targets[i] - currentBasis[0]);
        Vec d = now + (currentBasis[0] - eye);
        double z = dot(d, f), nz = dot(now, currentBasis[1]);
        if (z <= 0) continue;
        float nx = float((dot(now, currentBasis[2])/nz + 1)*width/2 - .5);
        float ny = float((height - dot(now, cross(currentBasis[2],currentBasis[1]))/nz*width)/2 - .5);
        double x = float((dot(d,r)/z+1)*hw/2-.5) - (nx - i%width) - jx;
        double y = float((hh-dot(d,up)/z*hw)/2-.5) - (ny - i/width) - jy;
        if (x+jx < -.5 || x+jx >= hw-.5 || y+jy < -.5 || y+jy >= hh-.5) continue;
        int ix = int(std::floor(x)), iy = int(std::floor(y));
        footprint[i] = {ix, iy, x-ix, y-iy};
        xmin = std::min(xmin, ix - 2);
        xmax = std::max(xmax, ix + 2);
        ymin = std::min(ymin, iy - 2);
        ymax = std::max(ymax, iy + 2);
    }
    if (xmax < 0)
        return;
    xmin = std::max(0, xmin);
    xmax = std::min(hw - 1, xmax);
    ymin = std::max(0, ymin);
    ymax = std::min(hh - 1, ymax);
    int stride = xmax - xmin + 1;
    std::vector<Sample> history(stride * (ymax - ymin + 1));
#pragma omp parallel for
    for (int y = ymin; y <= ymax; y++) {
        std::vector<Hit> hits;
        hits.reserve(count);
        for (int x = xmin; x <= xmax; x++) {
            Vec ray =
                f + r * ((2 * (x + .5 + jx) - hw) / hw) + up * ((hh - 2 * (y + .5 + jy)) / hw);
            hits.clear();
            for (const Plane &p : planes) {
                double det = dot(ray, p.det);
                if (std::abs(det) < 1e-12)
                    continue;
                double u = dot(ray, p.u) / det, v = dot(ray, p.v) / det, t = p.t / det;
                if (t > 0 && u >= -1e-12 && v >= -1e-12 && u + v <= 1 + 1e-12)
                    hits.push_back({std::round(t * 1e12) * 1e-12, p.id});
            }
            std::sort(hits.begin(), hits.end(), [](Hit a, Hit b) {
                return a.depth == b.depth ? a.id < b.id : a.depth < b.depth;
            });
            Sample &sample = history[(y - ymin) * stride + x - xmin];
            for (auto &h : sample.slot)
                h = {0, -1};
            int n = 0;
            double last = -1;
            for (auto h : hits) {
                if (h.depth <= last + 1e-10)
                    continue;
                if (n < 3)
                    sample.slot[n++] = h;
                if (n >= 2 && sample.slot[3].id < 0 && h.depth >= sample.slot[0].depth + gap - 1e-12)
                    sample.slot[3] = h;
                last = h.depth;
            }
        }
    }
#pragma omp parallel for
    for (int i = 0; i < width * height; i++) {
        Pixel p = footprint[i];
        if (p.x == -100)
            continue;
        unsigned mask = output[i];
        for (int k = 0; k < 4; k++) {
            constexpr unsigned flags[] = {15, 6, 4, 8};
            if ((mask & flags[k]) == flags[k]) continue;
            Vec residual{};
            double sum = 0;
            for (int dy=0; dy<2; ++dy) for (int dx=0; dx<2; ++dx) {
                int x=p.x+dx, y=p.y+dy;
                if (x<xmin || x>xmax || y<ymin || y>ymax) continue;
                Hit hit = history[(y-ymin)*stride+x-xmin].slot[k];
                if (hit.id != ids[i]) continue;
                Vec ray = f + r*((2*(x+.5+jx)-hw)/hw) + up*((hh-2*(y+.5+jy))/hw);
                double weight = (dx?p.fx:1-p.fx)*(dy?p.fy:1-p.fy);
                Vec q=fp32(ray*hit.depth);
                residual=residual+(q-(targets[i]-eye))*weight;
                sum+=weight;
            }
            if (sum>0 && dot(residual,residual)<=sum*sum*tolerance[i]*tolerance[i])
                mask |= flags[k];
        }
        output[i] = static_cast<uint8_t>(mask);
    }
}

extern "C" EXPORT void match_view(int width, int height, int hw, int hh, const Vec *targets,
                                  const int *ids, const double *tolerance, const Vec *triangles,
                                  int count, const Vec *currentBasis, const Vec *basis, double jx, double jy,
                                  uint8_t *output) {
    match_view_gap(width,height,hw,hh,targets,ids,tolerance,triangles,count,currentBasis,basis,jx,jy,1,output);
}

extern "C" EXPORT void first_hits(int w, int h, const Vec *triangles, int count, const Vec *basis,
                                  Vec *points, int *ids) {
    const Vec eye = basis[0], f = basis[1], r = basis[2], up = cross(r, f);
    std::vector<Plane> planes;
    for (int i = 0; i < count; i++) {
        Vec a = triangles[3 * i], e1 = triangles[3 * i + 1] - a, e2 = triangles[3 * i + 2] - a;
        Vec delta = eye - a, q = cross(delta, e1);
        double t = dot(e2, q);
        if (std::abs(t) >= 1e-12)
            planes.push_back({cross(e2, e1), cross(e2, delta), q, t, i});
    }
#pragma omp parallel for
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            Vec ray = f + r * ((2 * x + 1. - w) / w) + up * ((h - 2 * y - 1.) / w);
            double best = 1e100;
            int id = -1;
            for (const auto &p : planes) {
                double det = dot(p.det, ray);
                if (std::abs(det) < 1e-12)
                    continue;
                double u = dot(p.u, ray) / det, v = dot(p.v, ray) / det, t = p.t / det;
                if (t <= 0 || u < -1e-12 || v < -1e-12 || u + v > 1 + 1e-12)
                    continue;
                t = std::round(t * 1e12) * 1e-12;
                if (t < best) {
                    best = t;
                    id = p.id;
                }
            }
            ids[y * w + x] = id;
            points[y * w + x] = eye + ray * (id < 0 ? 0 : best);
        }
}
