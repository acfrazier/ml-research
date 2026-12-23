--!nonstrict
manifest {
    apiVersion = 2,
    name = "Shortcut Route Comparator",
    version = "1.0.0",
    author = "274bot",
    description = "Compares a hazard-avoiding route against a direct shortcut and takes the faster viable path.",
    category = "Navigation",
    tags = { "routing", "shortcut", "danger-zones", "compare" },
    settings = {
        permitDangerShortcut = {
            type = "boolean",
            default = true,
            label = "Permit danger-zone shortcut",
        },
    },
    capabilities = {},
}

local GOAL = { x = 3240, z = 3230, level = 0 }
local DANGER_BOX = { { minX = 3229, maxX = 3235, minZ = 3221, maxZ = 3227, level = 0 } }

return {
    tick = function(api: Api)
        local x, z, level = api.status.tile()
        if not x or not z or not level then
            api.wait()
            return
        end
        local here = { x = x, z = z, level = level }

        api.route.inspect(here, GOAL, { avoid = DANGER_BOX, max_expansions = 3500 })
        api.wait()
        local safeRes = api.route.result()
        local safeTicks = (safeRes and safeRes.ok) and safeRes.ticks or 999999

        api.route.inspect(here, GOAL, { max_expansions = 3500 })
        api.wait()
        local fastRes = api.route.result()
        local fastTicks = (fastRes and fastRes.ok) and fastRes.ticks or 999999

        local useShortcut = api.settings.bool("permitDangerShortcut", true) and fastTicks <= safeTicks
        api.log("route compare", "safe=" .. tostring(safeTicks), "fast=" .. tostring(fastTicks), "shortcut=" .. tostring(useShortcut))

        local w = api.walk.to(GOAL.x, GOAL.z, GOAL.level, {
            allowDangerZones = useShortcut,
            allow_teleports = false,
        })
        if w.failed then
            api.stop("walk failed")
        end

        local ladders = api.locs({ name = "Ladder", radius = 12 })
        if #ladders > 0 then
            api.loc.interact(ladders[1].tile, "Climb-up")
            api.wait()
        end
        api.stop("shortcut run complete")
    end,
}
