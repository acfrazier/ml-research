--!nonstrict
manifest {
    apiVersion = 2,
    name = "Walkable Perimeter Scout",
    version = "1.0.0",
    author = "274bot",
    description = "Probes surrounding tiles with api.walkable and moves to an open perimeter tile.",
    category = "Navigation",
    tags = { "walkable", "survey", "positioning" },
    settings = {
        ringRadius = {
            type = "number",
            default = 2,
            min = 1,
            max = 5,
            label = "Probe radius",
        },
        allowBankFetch = {
            type = "boolean",
            default = false,
            label = "Allow bank fetch",
        },
    },
    capabilities = {},
}

local walkableCount = 0
local probedCount = 0

return {
    tick = function(api: Api)
        local px, pz, level = api.status.tile()
        if not px or not pz or not level then
            api.wait()
            return
        end

        local rad = math.floor(api.settings.num("ringRadius", 2))
        local bestX, bestZ = px, pz
        local bestDist = -1
        walkableCount = 0
        probedCount = 0

        for dx = -rad, rad do
            for dz = -rad, rad do
                if dx ~= 0 or dz ~= 0 then
                    local tx, tz = px + dx, pz + dz
                    probedCount += 1
                    if api.walkable(tx, tz, level) then
                        walkableCount += 1
                        local d = math.abs(dx) + math.abs(dz)
                        if d > bestDist then
                            bestDist = d
                            bestX, bestZ = tx, tz
                        end
                    end
                end
            end
        end

        api.log("walkable survey", walkableCount, "of", probedCount, "target=", bestX, bestZ)
        local res = api.walk.to(bestX, bestZ, level, {
            allow_teleports = false,
            allow_bank_fetch = api.settings.bool("allowBankFetch", false),
        })
        api.stop(res.ok and "moved to open perimeter tile" or "walk failed")
    end,

    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(10, 26, 20, 0.8)"
        ctx:fillRect(10, 10, 200, 34)
        ctx.fillStyle = "#8ef5b2"
        ctx.font = "12px monospace"
        ctx:fillText("Walkable: " .. tostring(walkableCount) .. "/" .. tostring(probedCount), 18, 31)
    end,
}
