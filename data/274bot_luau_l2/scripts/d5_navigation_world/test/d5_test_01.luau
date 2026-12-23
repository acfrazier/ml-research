--!nonstrict
manifest {
    apiVersion = 2,
    name = "Safe-Zone Evacuation Planner",
    version = "1.0.0",
    author = "274bot",
    description = "Inspects a safe escape path around a threat box with nearest-bank and teleport fallback.",
    category = "Navigation",
    tags = { "evacuation", "routing", "safety", "bank" },
    settings = {
        emergencyButton = {
            type = "number",
            default = 1164,
            min = 1,
            max = 65535,
            label = "Emergency teleport button",
        },
    },
    capabilities = {},
}

local DRAYNOR_SAFE = { x = 3093, z = 3244, level = 0 }
local THREAT_ZONE = {
    { minX = 3150, maxX = 3175, minZ = 3210, maxZ = 3235, level = 0 },
}

return {
    tick = function(api: Api)
        local x, z, level = api.status.tile()
        if not x or not z or not level then
            api.wait()
            return
        end

        api.route.inspect({ x = x, z = z, level = level }, DRAYNOR_SAFE, {
            allow_teleports = true,
            allow_wilderness = false,
            avoid = THREAT_ZONE,
            max_expansions = 5000,
        })
        api.wait()

        local plan = api.route.result()
        if plan and plan.ok then
            api.log("evac route ok", "ticks=" .. tostring(plan.ticks), "hops=" .. tostring(#plan.hops))
            local w = api.walk.to(DRAYNOR_SAFE.x, DRAYNOR_SAFE.z, DRAYNOR_SAFE.level, {
                allow_teleports = true,
                allowDangerZones = false,
            })
            if w.ok then
                api.stop("evacuated to Draynor")
            end
        end

        local tpBtn = math.floor(api.settings.num("emergencyButton", 1164))
        api.log("evac fallback: bank + emergency teleport", tpBtn)
        api.walk.nearestBank()
        api.interface.button(tpBtn)
        api.wait()
        api.stop("emergency fallback triggered")
    end,
}
